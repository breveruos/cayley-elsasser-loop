"""Candidate F (Phase 1.5 Unification): ElsasserPlasmaLoopModel (Zero LayerNorm)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def quat_left_boris_double(h: Tensor, t: Tensor) -> Tensor:
    """Exact O(d) 3-flop Double-Angle Cayley SU(2) left-quaternion rotation (zero trig/sqrt/clamp).

    Squares u_1(t) = (1 - t^2, 2t) / (1 + t^2) in closed form:
      ||t|| = 0           ->   0 deg (I)
      ||t|| = sqrt(2) - 1 ->  90 deg (exact single-step Z_4 quarter-turn)
      ||t|| = 1.0         -> 180 deg (exact single-step Hahn pi-pulse: h -> -h)
    Preserves ||h||_2 identically on every 4D spinor block.
    h: [B, N, K, 4], t: [B, N, K, 3] -> [B, N, K, 4].
    """
    t2 = (t * t).sum(dim=-1, keepdim=True)
    inv = 1.0 / (1.0 + t2)
    a = (1.0 - t2) * inv
    b = 2.0 * inv
    uw = (a * a - b * b * t2).squeeze(-1)
    sv = (2.0 * a * b).squeeze(-1)
    tx, ty, tz = t.unbind(dim=-1)
    ux, uy, uz = sv * tx, sv * ty, sv * tz
    hw, hx, hy, hz = h.unbind(dim=-1)
    return torch.stack(
        (
            uw * hw - ux * hx - uy * hy - uz * hz,
            uw * hx + ux * hw + uy * hz - uz * hy,
            uw * hy - ux * hz + uy * hw + uz * hx,
            uw * hz + ux * hy - uy * hx + uz * hw,
        ),
        dim=-1,
    )


from .protocol import (
    EdgeBiasEncoder,
    InputEncoder,
    LoopModel,
    LoopOutput,
    RotaryEmbedding,
)
from .triton_plasma_ops import (
    can_use_triton_curl,
    can_use_triton_plasma,
    triton_attn_curl_biot_savart,
    triton_boris_dirac_etd_step,
    triton_boris_dirac_rot_swap,
    triton_elsasser_retract_bidir,
    triton_elsasser_retract_causal,
    triton_etd_drive_128,
    triton_ponderomotive_swiglu,
)


def dirac_chirality_swap_u(u_4d: Tensor, s: Tensor) -> Tensor:
    """Within-species rational Cayley Dirac bi-spinor chirality swap on u_4d: [B, N, 32, 4].

    Splits u into two non-mixing physical species:
      - Fast collisional species (24 spinors = 12 chiral pairs): (u[..., 0:12, :], u[..., 12:24, :])
      - Slow Vlasov echo species ( 8 spinors =  4 chiral pairs): (u[..., 24:28, :], u[..., 28:32, :])
    Preserves fast/slow timescale separation, ||u_L||^2 + ||u_R||^2, and B's Elsässer invariant identically.
    s: [B, N, 16, 1] -> [B, N, 32, 4].
    """
    n_spin_u = u_4d.shape[-2]
    n_pairs = s.shape[-2]
    n_fast_pairs = (3 * n_pairs) // 4   # 12 for Mu=16
    n_slow_pairs = n_pairs - n_fast_pairs  # 4 for Mu=16
    fast_split = n_fast_pairs
    fast_end = 2 * n_fast_pairs         # 24
    slow_mid = fast_end + n_slow_pairs  # 28
    assert slow_mid + n_slow_pairs == n_spin_u

    uFL = u_4d[..., :fast_split, :]
    uFR = u_4d[..., fast_split:fast_end, :]
    sF = s[..., :n_fast_pairs, :]
    sF2 = sF * sF
    invF = 1.0 / (1.0 + sF2)
    cF = (1.0 - sF2) * invF
    xiF = (2.0 * sF) * invF

    uSL = u_4d[..., fast_end:slow_mid, :]
    uSR = u_4d[..., slow_mid:, :]
    sS = s[..., n_fast_pairs:, :]
    sS2 = sS * sS
    invS = 1.0 / (1.0 + sS2)
    cS = (1.0 - sS2) * invS
    xiS = (2.0 * sS) * invS

    return torch.cat(
        (
            cF * uFL + xiF * uFR,
            -xiF * uFL + cF * uFR,
            cS * uSL + xiS * uSR,
            -xiS * uSL + cS * uSR,
        ),
        dim=-2,
    )


class ElsasserPlasmaLoopBlock(nn.Module):
    """Unified Elsässer-Helicity MHD + Two-Species Spinor Loop Block (Zero LN / F.normalize / clamp).

    Unifies all four Phase 1/1.5 breakthroughs:
      1. Stream 1 (B, 128 dims): Full-strength Woltjer-Taylor MHD retracted onto the strictly
         positive-definite, 1/N-normalized, permutation-equivariant Elsässer-Helicity surface
         I_k(B; Omega) = (1/(2N)) sum_i (||B_{i,k}||^2 + gamma_k * B_{i,k}.A_{i,k}) = I_{k,0}
         (and strictly causal 128-dim magnetic shell when causal=True).
      2. Stream 2 (u, 128 dims): Two-species spinor fluid (96 fast collisional [0.14, 0.42] +
         32 slow collisionless Vlasov echo [0.004, 0.025]) with within-species Dirac chirality swap.
      3. Full-state 3-flop Double-Angle Cayley SU(2) rotation across all 64 spinors + decoupled
         external RF magnetic/chirality coils Wext_ebs (d(t_ext)/dh == 0, exact 90/180-deg RF pulses).
      4. Unwrapped-V single-pass Schur Biot-Savart attention + Linear-Growth Ponderomotive SwiGLU
         on [B, u, A] (384 dims) + strictly causal k=3 Vlasov advection (causal=True only).
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        h_ff: int = 448,
        *,
        c_q: float = 10.0,
        c_s: float = 8.0,
        geom_fp32: bool = True,
        use_triton: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % 32 == 0 and (d_model // 4) % n_heads == 0, (
            f"d_model={d_model} must be divisible by 32 and (d_model//4) divisible by n_heads={n_heads}"
        )
        self.d = d_model
        self.d_model = d_model
        self.H = n_heads
        self.dh = d_model // n_heads
        self.K = d_model // 4            # 64 2D magnetic planes & 64 4D spinors across [B, u]
        self.d_half = d_model // 2       # 128 dims each for B and u
        self.Kh = self.K // n_heads      # 8 symplectic planes per head
        self.n_spin_u = self.d_half // 4 # 32 4D spinors in u
        self.Mu = self.n_spin_u // 2     # 16 within-species chiral pairs in u (12 fast + 4 slow)
        self.n_fast_pairs = (3 * self.Mu) // 4
        self.n_slow_pairs = self.Mu - self.n_fast_pairs
        self.u_fast_dim = 8 * self.n_fast_pairs  # 96
        self.u_slow_dim = 8 * self.n_slow_pairs  # 32
        self.h_ff = h_ff
        self.out_ebs = d_model + 3 * self.K + self.Mu  # 256 + 192 + 16 = 464
        self.c_q = float(c_q)
        self.c_s = float(c_s)
        self.au_min = 0.002
        self.au_max = 0.60
        self.geom_fp32 = geom_fp32
        self.use_triton = use_triton

        # Core linear projections (exact P_core budget = 988,592)
        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=False)          # 196,608
        self.Wo_ebs = nn.Linear(d_model, self.out_ebs, bias=False)       # 118,784
        self.Wext_ebs = nn.Linear(d_model, self.out_ebs, bias=False)     # 118,784
        self.Wgu = nn.Linear(3 * self.d_half, 2 * h_ff, bias=False)      # 344,064
        self.W2_ebs = nn.Linear(h_ff, self.out_ebs, bias=False)          # 207,872

        # Strictly causal k=3 depthwise Vlasov advection (1,024 params; active ONLY when causal=True)
        self.vlasov_conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, bias=False)
        self.vlasov_g = nn.Parameter(torch.full((1, 1, d_model), 0.25))

        # Stream 1 (B: 128 dims) — Full-strength Woltjer-Taylor resistive MHD (640 params)
        e1_init = torch.logspace(math.log10(0.25), math.log10(0.45), self.d_half)
        e2_init = torch.logspace(math.log10(0.18), math.log10(0.32), self.d_half)
        self.eta_B1_raw = nn.Parameter(torch.log((e1_init - 0.10) / (0.70 - e1_init)))
        self.eta_B2_raw = nn.Parameter(torch.log((e2_init - 0.08) / (0.60 - e2_init)))
        self.b_B1_raw = nn.Parameter(torch.full((self.d_half,), math.log(0.65 / (1.5 - 0.65))))
        self.b_B2_raw = nn.Parameter(torch.full((self.d_half,), math.log(0.20 / (1.5 - 0.20))))
        self.gamma_H_raw = nn.Parameter(torch.full((self.K,), math.log(0.35 / (0.60 - 0.35))))
        self.mu_raw = nn.Parameter(torch.full((self.K,), math.atanh(0.25 / 0.45)))

        # Stream 2 (u: 96 fast collisional + 32 slow Vlasov echo) (576 params)
        au_init = torch.cat(
            (
                torch.logspace(math.log10(0.14), math.log10(0.42), self.u_fast_dim),
                torch.logspace(math.log10(0.004), math.log10(0.025), self.u_slow_dim),
            ),
            dim=0,
        )
        au_logit = torch.log((au_init - self.au_min) / (self.au_max - au_init))
        self.a_u1 = nn.Parameter(au_logit.clone())
        self.a_u2 = nn.Parameter(au_logit.clone())
        self.b_u1_raw = nn.Parameter(torch.full((self.d_half,), math.log(0.85 / (1.5 - 0.85))))
        self.b_u2_raw = nn.Parameter(torch.full((self.d_half,), math.log(0.15 / (1.5 - 0.15))))
        self.w_alf_raw = nn.Parameter(torch.randn(self.K) * 0.15)

        # Full-state SU(2) & within-u Dirac swap frequencies (240 params)
        wB_logit = math.log(0.6 / (3.0 - 0.6))
        ws_logit = math.log(0.6 / (3.0 - 0.6))
        self.wB1_raw = nn.Parameter(torch.full((self.K,), wB_logit))
        self.wB2_raw = nn.Parameter(torch.full((self.K,), wB_logit))
        self.wB_ext_raw = nn.Parameter(torch.full((self.K,), math.log(0.75 / (1.5 - 0.75))))
        self.ws1_raw = nn.Parameter(torch.full((self.Mu,), ws_logit))
        self.ws2_raw = nn.Parameter(torch.full((self.Mu,), ws_logit))
        self.ws_ext_raw = nn.Parameter(torch.full((self.Mu,), math.log(0.75 / (2.0 - 0.75))))

        self._init_weights()

    def _init_weights(self) -> None:
        d = self.d_model
        h_ff = self.h_ff
        with torch.no_grad():
            for i in range(3):
                nn.init.xavier_normal_(self.Wqkv.weight[i * d : (i + 1) * d], gain=1.0)

            nn.init.xavier_normal_(self.Wo_ebs.weight[:d], gain=1.0)
            nn.init.xavier_normal_(self.Wo_ebs.weight[d:], gain=0.5)

            nn.init.orthogonal_(self.Wext_ebs.weight[:d])
            nn.init.zeros_(self.Wext_ebs.weight[d:])

            for i in range(2):
                nn.init.xavier_normal_(self.Wgu.weight[i * h_ff : (i + 1) * h_ff], gain=1.0)

            nn.init.xavier_normal_(self.W2_ebs.weight[:d], gain=0.85)
            nn.init.xavier_normal_(self.W2_ebs.weight[d:], gain=0.5)

            nn.init.normal_(self.vlasov_conv.weight, std=0.08)

    def project_coil(self, u: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Compute decoupled external electric, RF magnetic, and RF chirality coils from input u."""
        Bsz, N, _ = u.shape
        d = self.d_model
        ext = self.Wext_ebs(u)
        if self.geom_fp32 and torch.is_autocast_enabled():
            with torch.amp.autocast(device_type=u.device.type, enabled=False):
                ext_f = ext.float()
                wB_ext = (1.5 * torch.sigmoid(self.wB_ext_raw.float())).view(1, 1, self.K, 1)
                ws_ext = (2.0 * torch.sigmoid(self.ws_ext_raw.float())).view(1, 1, self.Mu, 1)
                E_ext = ext_f[..., :d]
                t_ext = wB_ext * torch.tanh(ext_f[..., d : d + 3 * self.K]).reshape(Bsz, N, self.K, 3)
                s_ext = ws_ext * torch.tanh(ext_f[..., d + 3 * self.K :]).reshape(Bsz, N, self.Mu, 1)
            return E_ext, t_ext, s_ext

        dtype = ext.dtype
        wB_ext = (1.5 * torch.sigmoid(self.wB_ext_raw.to(dtype))).view(1, 1, self.K, 1)
        ws_ext = (2.0 * torch.sigmoid(self.ws_ext_raw.to(dtype))).view(1, 1, self.Mu, 1)
        E_ext = ext[..., :d]
        t_ext = wB_ext * torch.tanh(ext[..., d : d + 3 * self.K]).reshape(Bsz, N, self.K, 3)
        s_ext = ws_ext * torch.tanh(ext[..., d + 3 * self.K :]).reshape(Bsz, N, self.Mu, 1)
        return E_ext, t_ext, s_ext

    def precompute_I0(self, B0_flat: Tensor, causal: bool) -> Tensor:
        """Exact initial Elsässer-Helicity target I0 from B^(0) (1/N-normalized bidir; per-token shell causal)."""
        Bsz, N, _ = B0_flat.shape
        b2 = (B0_flat.reshape(Bsz, N, self.K, 2).pow(2)).sum(dim=-1)  # [Bsz, N, K]
        if not causal:
            return 0.5 * b2.mean(dim=1)   # [Bsz, K]
        return 0.5 * b2.mean(dim=-1)      # [Bsz, N]

    def _compute_omega(self, P: Tensor, causal: bool) -> Tensor:
        """Schur-normalized skew circulation Omega (||Omega||_2 < 1 for ALL N!) or strictly causal tril(-1)."""
        N = P.shape[-1]
        if not causal:
            col_sum = P.sum(dim=-2, keepdim=True)  # [B, H, 1, N] >= 0 -> denom >= 1
            M = P / (1.0 + col_sum)
            return 0.5 * (M - M.transpose(-1, -2))
        mask = torch.tril(torch.ones((N, N), device=P.device, dtype=P.dtype), diagonal=-1)
        return P * mask

    def _apply_curl(self, B_2d: Tensor, Omega: Tensor) -> Tensor:
        """A = (Omega (x) J_2) B. B_2d: [Bsz, N, K, 2], Omega: [Bsz, H, N, N] -> A: [Bsz, N, K, 2]."""
        Bsz, N, K, _ = B_2d.shape
        Bh = B_2d.reshape(Bsz, N, self.H, self.Kh, 2)
        JBh = torch.stack((Bh[..., 1], -Bh[..., 0]), dim=-1).permute(0, 2, 1, 3, 4)  # [B, H, N, Kh, 2]
        Ah = torch.matmul(Omega, JBh.reshape(Bsz, self.H, N, 2 * self.Kh))
        return Ah.permute(0, 2, 1, 3).reshape(Bsz, N, K, 2)

    def _biot_savart(self, B_flat: Tensor, P: Tensor, causal: bool) -> Tensor:
        """Convenience wrapper computing A = (Omega(P) (x) J_2) B (uses fused Triton Attention-Curl when enabled)."""
        Bsz, N, _ = B_flat.shape
        if self.use_triton and can_use_triton_curl(B_flat, N):
            return triton_attn_curl_biot_savart(B_flat, P.to(B_flat.dtype), self.H, causal=causal)
        Omega = self._compute_omega(P, causal=causal)
        return self._apply_curl(B_flat.reshape(Bsz, N, self.K, 2), Omega)

    def _elsasser_retract(
        self,
        B_cand: Tensor,
        curl_ctx: Tensor,
        gamma_H: Tensor,
        I_target: Tensor,
        causal: bool,
        *,
        use_fused_curl: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Strictly positive-definite Elsässer-Helicity retraction (Triton-fusable reduction kernel).

        Bidirectional: I_k = (1/(2N)) sum_i (||B_{i,k}||^2 + gamma_k * B_{i,k}.A_{i,k}) -> exact 1-sqrt scale.
        Causal: per-token magnetic shell I(i) = (1/(2K)) sum_k (||B||^2 + gamma_k * 2||B||^2(B.A)/(||B||^2+||A||^2+eps)).
        When use_fused_curl=True, curl_ctx is P [B, H, N, N] and M/Omega are never materialized in HBM.
        """
        eps = 1e-12 if B_cand.dtype == torch.float64 else 1e-6
        if use_fused_curl:
            A_cand = triton_attn_curl_biot_savart(B_cand, curl_ctx, self.H, causal=causal)
        else:
            A_cand = self._apply_curl(B_cand, curl_ctx)
        if self.use_triton and can_use_triton_plasma(B_cand, B_cand.shape[1]):
            if not causal:
                return triton_elsasser_retract_bidir(B_cand, A_cand, gamma_H, I_target, eps=eps)
            B_ret, I_cur = triton_elsasser_retract_causal(B_cand, A_cand, gamma_H, I_target, eps=eps)
            if use_fused_curl:
                A_ret = triton_attn_curl_biot_savart(B_ret, curl_ctx, self.H, causal=True)
            else:
                A_ret = self._apply_curl(B_ret, curl_ctx)
            return B_ret, A_ret, I_cur

        b2 = (B_cand * B_cand).sum(dim=-1)  # [Bsz, N, K]
        ba = (B_cand * A_cand).sum(dim=-1)  # [Bsz, N, K]
        gH = gamma_H.view(1, 1, self.K)

        if not causal:
            I_cur = 0.5 * (b2 + gH * ba).mean(dim=1)                  # [Bsz, K]
            scale = torch.sqrt((I_target + eps) / (I_cur + eps))      # [Bsz, K]
            s_view = scale.unsqueeze(1).unsqueeze(-1)                 # [Bsz, 1, K, 1]
            B_ret = s_view * B_cand
            A_ret = s_view * A_cand
            I_after = 0.5 * (
                (B_ret * B_ret).sum(dim=-1) + gH * (B_ret * A_ret).sum(dim=-1)
            ).mean(dim=1)
            return B_ret, A_ret, I_after

        a2 = (A_cand * A_cand).sum(dim=-1)
        hel_dens = (2.0 * b2 * ba) / (b2 + a2 + eps)
        I_cur = 0.5 * (b2 + gH * hel_dens).mean(dim=-1)               # [Bsz, N]
        scale = torch.sqrt((I_target + eps) / (I_cur + eps))          # [Bsz, N]
        B_ret = scale.unsqueeze(-1).unsqueeze(-1) * B_cand
        A_ret = self._apply_curl(B_ret, curl_ctx)
        return B_ret, A_ret, I_cur

    def _pair_rates_u(self, au: Tensor) -> Tensor:
        """Compute average damping rate per chiral pair in u: [1, 1, Mu, 1]."""
        au_spin = au.view(self.n_spin_u, 4).mean(dim=-1)  # [32]
        nf = self.n_fast_pairs
        fe = 2 * nf
        sm = fe + self.n_slow_pairs
        fast_pair = 0.5 * (au_spin[:nf] + au_spin[nf:fe])
        slow_pair = 0.5 * (au_spin[fe:sm] + au_spin[sm:])
        return torch.cat((fast_pair, slow_pair), dim=0).view(1, 1, self.Mu, 1)

    def _substep1_geom(
        self,
        h: Tensor,
        P: Tensor,
        ebs1: Tensor,
        v_adv: Optional[Tensor],
        E_ext: Optional[Tensor],
        t_ext: Optional[Tensor],
        s_ext: Optional[Tensor],
        I0: Tensor,
        causal: bool,
    ) -> Tuple[Tensor, Tensor, Tensor, bool]:
        """Self-contained Sub-step 1 geometric kernel (contiguous [B, N, d], Triton-fusable)."""
        Bsz, N, d = h.shape
        dtype = h.dtype

        eta_B1 = 0.10 + 0.60 * torch.sigmoid(self.eta_B1_raw.to(dtype))
        au1 = self.au_min + (self.au_max - self.au_min) * torch.sigmoid(self.a_u1.to(dtype))
        rate1_K_1d = torch.cat((eta_B1, au1), dim=0).view(self.K, 4).mean(dim=-1)
        au1_Mu_v = self._pair_rates_u(au1)

        gamma_H = 0.60 * torch.sigmoid(self.gamma_H_raw.to(dtype))
        mu_1d = 0.45 * torch.tanh(self.mu_raw.to(dtype))
        w_alf_1d = 0.45 * torch.tanh(self.w_alf_raw.to(dtype))
        wB1_1d = 3.0 * torch.sigmoid(self.wB1_raw.to(dtype))
        ws1_1d = 3.0 * torch.sigmoid(self.ws1_raw.to(dtype))

        if self.use_triton and can_use_triton_plasma(h, N):
            use_fused_curl = can_use_triton_curl(h, N)
            curl_ctx = P.to(dtype) if use_fused_curl else self._compute_omega(P.to(dtype), causal=causal)
            scale_B1 = 0.25 * rate1_K_1d * wB1_1d
            scale_s1 = 0.50 * au1_Mu_v.view(self.Mu) * ws1_1d
            B_rot, u_sw1 = triton_boris_dirac_rot_swap(
                h,
                ebs1[..., d:],
                scale_B1,
                scale_s1,
                t_ext.to(dtype) if t_ext is not None else None,
                s_ext.to(dtype) if s_ext is not None else None,
            )
            if use_fused_curl:
                A1_pre = triton_attn_curl_biot_savart(B_rot, curl_ctx, self.H, causal=causal)
            else:
                A1_pre = self._apply_curl(B_rot.reshape(Bsz, N, self.K, 2), curl_ctx)

            if E_ext is not None:
                E_ext_d = E_ext.to(dtype)
                B_ext_s: Optional[Tensor] = E_ext_d[..., : self.d_half]
                u_ext_s: Optional[Tensor] = E_ext_d[..., self.d_half :]
                b_B1: Optional[Tensor] = 1.5 * torch.sigmoid(self.b_B1_raw.to(dtype))
                b_u1: Optional[Tensor] = 1.5 * torch.sigmoid(self.b_u1_raw.to(dtype))
            else:
                B_ext_s, u_ext_s, b_B1, b_u1 = None, None, None, None

            if v_adv is not None:
                vg_d = self.vlasov_g.to(dtype).view(d)
                v_adv_B: Optional[Tensor] = v_adv[..., : self.d_half]
                v_adv_u: Optional[Tensor] = v_adv[..., self.d_half :]
                vg_B: Optional[Tensor] = vg_d[: self.d_half]
                vg_u: Optional[Tensor] = vg_d[self.d_half :]
            else:
                v_adv_B, v_adv_u, vg_B, vg_u = None, None, None, None

            B_cand1 = triton_etd_drive_128(
                B_rot,
                ebs1[..., : self.d_half],
                A1_pre.reshape(Bsz, N, self.d_half),
                eta_B1,
                mu_1d,
                B_ext_s,
                b_B1,
                v_adv_B,
                vg_B,
                c_s=self.c_s,
            )
            B_mid_2d, A_mid_2d, _ = self._elsasser_retract(
                B_cand1.reshape(Bsz, N, self.K, 2),
                curl_ctx,
                gamma_H,
                I0.to(dtype),
                causal=causal,
                use_fused_curl=use_fused_curl,
            )
            B_mid = B_mid_2d.reshape(Bsz, N, self.d_half)

            u_mid = triton_etd_drive_128(
                u_sw1,
                ebs1[..., self.d_half : d],
                A_mid_2d.reshape(Bsz, N, self.d_half),
                au1,
                -w_alf_1d,
                u_ext_s,
                b_u1,
                v_adv_u,
                vg_u,
                c_s=self.c_s,
            )
            h_mid = torch.cat((B_mid, u_mid), dim=-1)
            return h_mid, A_mid_2d, curl_ctx, use_fused_curl

        Omega = self._compute_omega(P.to(dtype), causal=causal)

        rate1_K = rate1_K_1d.view(1, 1, self.K, 1)
        au1_Mu = au1_Mu_v
        mu = mu_1d.view(1, 1, self.K, 1)
        w_alf = w_alf_1d.view(1, 1, self.K, 1)

        E1_raw = ebs1[..., :d]
        if v_adv is not None:
            E1_raw = E1_raw + self.vlasov_g.to(dtype) * v_adv
        F_B1 = E1_raw[..., : self.d_half]
        F_u1 = E1_raw[..., self.d_half :]

        wB1 = wB1_1d.view(1, 1, self.K, 1)
        ws1 = ws1_1d.view(1, 1, self.Mu, 1)
        t1 = 0.25 * rate1_K * wB1 * torch.tanh(ebs1[..., d : d + 3 * self.K]).reshape(Bsz, N, self.K, 3)
        s1 = 0.50 * au1_Mu * ws1 * torch.tanh(ebs1[..., d + 3 * self.K :]).reshape(Bsz, N, self.Mu, 1)
        if t_ext is not None:
            t1 = t1 + t_ext.to(dtype)
        if s_ext is not None:
            s1 = s1 + s_ext.to(dtype)

        h_rot = quat_left_boris_double(h.reshape(Bsz, N, self.K, 4), t1).reshape(Bsz, N, d)
        B_rot = h_rot[..., : self.d_half]
        u_sw1 = dirac_chirality_swap_u(
            h_rot[..., self.d_half :].reshape(Bsz, N, self.n_spin_u, 4), s1
        ).reshape(Bsz, N, self.d_half)
        A1_pre = self._apply_curl(B_rot.reshape(Bsz, N, self.K, 2), Omega)

        if E_ext is not None:
            E_ext_d = E_ext.to(dtype)
            B_ext = E_ext_d[..., : self.d_half]
            u_ext = E_ext_d[..., self.d_half :]
            b_B1 = (1.5 * torch.sigmoid(self.b_B1_raw.to(dtype))).view(1, 1, self.d_half)
            b_u1 = (1.5 * torch.sigmoid(self.b_u1_raw.to(dtype))).view(1, 1, self.d_half)
            fb1_in = F_B1 + b_B1 * B_ext
            fu1_in = F_u1 + b_u1 * u_ext
        else:
            fb1_in = F_B1
            fu1_in = F_u1

        B_tgt1 = self.c_s * torch.tanh(fb1_in / self.c_s) + (mu * A1_pre).reshape(Bsz, N, self.d_half)
        eta1_v = eta_B1.view(1, 1, self.d_half)
        B_cand1 = (1.0 - eta1_v) * B_rot + eta1_v * B_tgt1
        B_mid_2d, A_mid_2d, _ = self._elsasser_retract(
            B_cand1.reshape(Bsz, N, self.K, 2), Omega, gamma_H, I0.to(dtype), causal=causal
        )
        B_mid = B_mid_2d.reshape(Bsz, N, self.d_half)

        u_drive1 = self.c_s * torch.tanh(fu1_in / self.c_s) - (w_alf * A_mid_2d).reshape(Bsz, N, self.d_half)
        au1_v = au1.view(1, 1, self.d_half)
        u_mid = (1.0 - au1_v) * u_sw1 + au1_v * u_drive1

        h_mid = torch.cat((B_mid, u_mid), dim=-1)
        return h_mid, A_mid_2d, Omega, False

    def _substep2_geom(
        self,
        h_mid: Tensor,
        ebs2: Tensor,
        curl_ctx: Tensor,
        E_ext: Optional[Tensor],
        I0: Tensor,
        causal: bool,
        *,
        use_fused_curl: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Self-contained Sub-step 2 geometric kernel (pure Taylor B + half-damped carrier u)."""
        Bsz, N, d = h_mid.shape
        dtype = h_mid.dtype

        eta_B2 = 0.08 + 0.52 * torch.sigmoid(self.eta_B2_raw.to(dtype))
        au2 = self.au_min + (self.au_max - self.au_min) * torch.sigmoid(self.a_u2.to(dtype))
        rate2_K_1d = torch.cat((eta_B2, au2), dim=0).view(self.K, 4).mean(dim=-1)
        au2_Mu_v = self._pair_rates_u(au2)
        gamma_H = 0.60 * torch.sigmoid(self.gamma_H_raw.to(dtype))
        wB2_1d = 3.0 * torch.sigmoid(self.wB2_raw.to(dtype))
        ws2_1d = 3.0 * torch.sigmoid(self.ws2_raw.to(dtype))

        if self.use_triton and can_use_triton_plasma(h_mid, N):
            scale_B2 = 0.25 * rate2_K_1d * wB2_1d
            scale_s2 = 0.50 * au2_Mu_v.view(self.Mu) * ws2_1d
            if E_ext is not None:
                E_ext_d: Optional[Tensor] = E_ext.to(dtype)
                b_B2: Optional[Tensor] = 1.5 * torch.sigmoid(self.b_B2_raw.to(dtype))
                b_u2: Optional[Tensor] = 1.5 * torch.sigmoid(self.b_u2_raw.to(dtype))
            else:
                E_ext_d, b_B2, b_u2 = None, None, None

            B_cand2, u_next = triton_boris_dirac_etd_step(
                h_mid,
                ebs2,
                eta_B2,
                b_B2,
                au2,
                b_u2,
                scale_B2,
                scale_s2,
                E_ext_d,
                c_s=self.c_s,
            )
            B_next_2d, A_next_2d, I_next = self._elsasser_retract(
                B_cand2.reshape(Bsz, N, self.K, 2),
                curl_ctx,
                gamma_H,
                I0.to(dtype),
                causal=causal,
                use_fused_curl=use_fused_curl,
            )
            h_next = torch.cat((B_next_2d.reshape(Bsz, N, self.d_half), u_next), dim=-1)
            return h_next, A_next_2d, I_next

        rate2_K = rate2_K_1d.view(1, 1, self.K, 1)
        au2_Mu = au2_Mu_v

        F_B2 = ebs2[..., : self.d_half]
        F_u2 = ebs2[..., self.d_half : d]

        wB2 = wB2_1d.view(1, 1, self.K, 1)
        ws2 = ws2_1d.view(1, 1, self.Mu, 1)
        t2 = 0.25 * rate2_K * wB2 * torch.tanh(ebs2[..., d : d + 3 * self.K]).reshape(Bsz, N, self.K, 3)
        s2 = 0.50 * au2_Mu * ws2 * torch.tanh(ebs2[..., d + 3 * self.K :]).reshape(Bsz, N, self.Mu, 1)

        h_rot2 = quat_left_boris_double(h_mid.reshape(Bsz, N, self.K, 4), t2).reshape(Bsz, N, d)
        B_rot2 = h_rot2[..., : self.d_half]
        u_sw2 = dirac_chirality_swap_u(
            h_rot2[..., self.d_half :].reshape(Bsz, N, self.n_spin_u, 4), s2
        ).reshape(Bsz, N, self.d_half)

        if E_ext is not None:
            E_ext_d = E_ext.to(dtype)
            B_ext = E_ext_d[..., : self.d_half]
            u_ext = E_ext_d[..., self.d_half :]
            b_B2 = (1.5 * torch.sigmoid(self.b_B2_raw.to(dtype))).view(1, 1, self.d_half)
            b_u2 = (1.5 * torch.sigmoid(self.b_u2_raw.to(dtype))).view(1, 1, self.d_half)
            fb2_in = F_B2 + b_B2 * B_ext
            fu2_in = 0.5 * u_sw2 + F_u2 + b_u2 * u_ext
        else:
            fb2_in = F_B2
            fu2_in = 0.5 * u_sw2 + F_u2

        B_tgt2 = self.c_s * torch.tanh(fb2_in / self.c_s)
        eta2_v = eta_B2.view(1, 1, self.d_half)
        B_cand2 = (1.0 - eta2_v) * B_rot2 + eta2_v * B_tgt2
        B_next_2d, A_next_2d, I_next = self._elsasser_retract(
            B_cand2.reshape(Bsz, N, self.K, 2),
            curl_ctx,
            gamma_H,
            I0.to(dtype),
            causal=causal,
            use_fused_curl=use_fused_curl,
        )

        u_drive2 = self.c_s * torch.tanh(fu2_in / self.c_s)
        au2_v = au2.view(1, 1, self.d_half)
        u_next = (1.0 - au2_v) * u_sw2 + au2_v * u_drive2

        h_next = torch.cat((B_next_2d.reshape(Bsz, N, self.d_half), u_next), dim=-1)
        return h_next, A_next_2d, I_next

    def forward(
        self,
        h: Tensor,
        ext_fields: Optional[Tuple[Tensor, Tensor, Tensor]],
        I0: Tensor,
        rope: Optional[RotaryEmbedding] = None,
        *,
        pos_ids: Optional[Tensor] = None,
        edge_bias: Optional[Tensor] = None,
        causal: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        Bsz, N, d = h.shape
        orig_dtype = h.dtype
        use_fp32_geom = self.geom_fp32 and torch.is_autocast_enabled()

        if ext_fields is not None:
            E_ext, t_ext, s_ext = ext_fields
        else:
            E_ext, t_ext, s_ext = None, None, None

        # --- Sub-step 1: Unwrapped-V Attention + Schur Biot-Savart + Full-State SU(2)/u-Dirac + Elsässer ---
        Q0, K0, V0 = self.Wqkv(h).chunk(3, dim=-1)
        Q = (self.c_q * torch.tanh(Q0 / self.c_q)).reshape(Bsz, N, self.H, self.dh).transpose(1, 2)
        K = (self.c_q * torch.tanh(K0 / self.c_q)).reshape(Bsz, N, self.H, self.dh).transpose(1, 2)
        V = V0.reshape(Bsz, N, self.H, self.dh).transpose(1, 2)
        if rope is not None:
            Q, K = rope.apply(Q, K, pos_ids=pos_ids)

        logits = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(self.dh)
        if edge_bias is not None:
            logits = logits + edge_bias.to(logits.dtype)
        if causal:
            fut = torch.triu(torch.ones((N, N), device=h.device, dtype=torch.bool), diagonal=1)
            logits = logits.masked_fill(fut, float("-inf"))
        P = torch.softmax(logits, dim=-1)

        a_out = torch.matmul(P.to(V.dtype), V).transpose(1, 2).reshape(Bsz, N, d)
        ebs1 = self.Wo_ebs(a_out)

        v_adv: Optional[Tensor] = None
        if causal:
            v_adv = self.vlasov_conv(F.pad(h.transpose(1, 2), (2, 0))).transpose(1, 2)

        if use_fp32_geom:
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                h_mid_f, A_mid_f, curl_ctx_f, fused_curl = self._substep1_geom(
                    h.float(),
                    P.float(),
                    ebs1.float(),
                    v_adv.float() if v_adv is not None else None,
                    E_ext.float() if E_ext is not None else None,
                    t_ext.float() if t_ext is not None else None,
                    s_ext.float() if s_ext is not None else None,
                    I0.float(),
                    causal=causal,
                )
            h_mid = h_mid_f.to(orig_dtype)
            A_mid = A_mid_f.to(orig_dtype)
        else:
            h_mid, A_mid, curl_ctx_f, fused_curl = self._substep1_geom(
                h, P, ebs1, v_adv, E_ext, t_ext, s_ext, I0, causal=causal
            )

        # --- Sub-step 2: Ponderomotive SwiGLU on [B_mid, u_mid, A_mid] + SU(2)/u-Dirac + Elsässer ---
        glu_in = torch.cat((h_mid, A_mid.reshape(Bsz, N, self.d_half)), dim=-1)
        gu = self.Wgu(glu_in)
        if self.use_triton and can_use_triton_plasma(gu, N):
            m_hid = triton_ponderomotive_swiglu(gu)
        else:
            g0, u0 = gu.chunk(2, dim=-1)
            m_hid = F.silu(2.0 * torch.tanh(g0 / 2.0)) * u0
        ebs2 = self.W2_ebs(m_hid)

        if use_fp32_geom:
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                h_next_f, A_next_f, I_next = self._substep2_geom(
                    h_mid.float(),
                    ebs2.float(),
                    curl_ctx_f,
                    E_ext.float() if E_ext is not None else None,
                    I0.float(),
                    causal=causal,
                    use_fused_curl=fused_curl,
                )
            h_next = h_next_f.to(orig_dtype)
            A_next = A_next_f.to(orig_dtype)
        else:
            h_next, A_next, I_next = self._substep2_geom(
                h_mid, ebs2, curl_ctx_f, E_ext, I0, causal=causal, use_fused_curl=fused_curl
            )

        return h_next, A_next, I_next


class ElsasserPlasmaLoopModel(LoopModel):
    """Candidate F full LoopModel: Elsässer-Helicity MHD + Two-Species Spinor Fluid (Zero LN).

    Default: d=256, H=8 (dh=32), h_ff=448 -> P_core = 988,592 exact (+0.47% vs 984K).
    RoPE auto-rule: applied whenever (pos_ids is not None) or (edge_attr is None), giving exact
    FP64 permutation equivariance (<1e-14) on graph/DAG tasks with pos_ids=None + edge_attr.
    """

    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        h_ff: int = 448,
        c_q: float = 10.0,
        c_s: float = 8.0,
        use_rope: Optional[bool] = None,
        use_helicity_readout: bool = True,
        geom_fp32: bool = True,
        use_triton: bool = False,
        compile_block: bool = False,
        input_mode: str = "tokens",
        in_features: Optional[int] = None,
        num_edge_types: int = 16,
        aux_classes: int = 0,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        assert d_model % 32 == 0 and (d_model // 4) % n_heads == 0, (
            f"d_model={d_model} must be divisible by 32 and (d_model//4) divisible by n_heads={n_heads}"
        )
        self.d_model = d_model
        self.d_obs = d_model
        self.K = d_model // 4
        self.d_half = d_model // 2
        self.zero_ln = True
        self.head_norm = False
        self.use_rope_override = use_rope
        self.use_helicity_readout = use_helicity_readout

        self.encoder = InputEncoder(vocab_size, d_model, input_mode=input_mode, in_features=in_features)
        self.edge_emb = EdgeBiasEncoder(num_edge_types, n_heads) if num_edge_types > 0 else None
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max_seq_len)

        self.loop_block: nn.Module = ElsasserPlasmaLoopBlock(
            d_model=d_model,
            n_heads=n_heads,
            h_ff=h_ff,
            c_q=c_q,
            c_s=c_s,
            geom_fp32=geom_fp32,
            use_triton=use_triton,
        )

        # Helicity-aware readout [B (d/2), u (d/2), A (d/2)] = 3*d/2 dims, strictly zero final norm
        readout_dim = (d_model + self.d_half) if use_helicity_readout else d_model
        self.head = nn.Linear(readout_dim, out_classes)
        self.aux_head = nn.Linear(readout_dim, aux_classes) if aux_classes > 0 else None

        if compile_block:
            self.enable_block_compile(dynamic=True)

    @property
    def _raw_loop_block(self) -> ElsasserPlasmaLoopBlock:
        return getattr(self.loop_block, "_orig_mod", self.loop_block)  # type: ignore[return-value]

    def _encode_unit_rms(self, x: Tensor) -> Tensor:
        """Scale discrete token embeddings to unit RMS ~1.0; keep continuous inputs unwrapped."""
        h = self.encoder(x)
        if self.encoder.input_mode == "tokens" and not x.is_floating_point():
            h = h * math.sqrt(float(self.d_model))
        return h

    def _select_rope(self, pos_ids: Optional[Tensor], edge_attr: Optional[Tensor]) -> Optional[RotaryEmbedding]:
        if self.use_rope_override is not None:
            return self.rope if self.use_rope_override else None
        return self.rope if (pos_ids is not None or edge_attr is None) else None

    def _readout_features(self, h: Tensor, A_vec: Optional[Tensor]) -> Tensor:
        if not self.use_helicity_readout:
            return h
        Bsz, N, _ = h.shape
        if A_vec is None:
            A_flat = torch.zeros((Bsz, N, self.d_half), device=h.device, dtype=h.dtype)
        else:
            A_flat = A_vec.reshape(Bsz, N, self.d_half)
        return torch.cat((h, A_flat), dim=-1)

    def _readout(self, h: Tensor, A_vec: Optional[Tensor]) -> Tensor:
        return self.head(self._readout_features(h, A_vec))

    def _helicity_abs_mean(self, h: Tensor, A_vec: Tensor) -> Tensor:
        Bsz, N, _ = h.shape
        B_vec = h[..., : self.d_half].float().reshape(Bsz, N, self.K, 2)
        H_k = 0.5 * (B_vec * A_vec.float()).sum(dim=(1, 3))
        return H_k.abs().mean()

    def forward(
        self,
        tokens: Tensor,
        num_loops: int,
        *,
        pos_ids: Optional[Tensor] = None,
        causal: bool = False,
        edge_attr: Optional[Tensor] = None,
        step_inputs: Optional[Tensor] = None,
        return_all_logits: bool = False,
        return_trajectory: bool = False,
        halt_tol: Optional[float] = None,
        halt_min_loops: int = 4,
    ) -> LoopOutput:
        raw_blk = self._raw_loop_block
        x0 = self._encode_unit_rms(tokens)
        h = x0
        Bsz = h.shape[0]
        edge_bias = self.edge_emb(edge_attr) if (self.edge_emb is not None and edge_attr is not None) else None
        rope_active = self._select_rope(pos_ids, edge_attr)

        # Precompute exact initial Elsässer-Helicity target I0 in FP32 when autocasting
        if raw_blk.geom_fp32 and torch.is_autocast_enabled():
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                I0 = raw_blk.precompute_I0(x0[..., : self.d_half].float(), causal=causal)
        else:
            I0 = raw_blk.precompute_I0(x0[..., : self.d_half], causal=causal)

        # Static tasks: precompute (E_ext, t_ext, s_ext) once; streaming Test A2: project step_inputs[step]
        static_ext = raw_blk.project_coil(x0) if step_inputs is None else None

        traj: Optional[List[Tensor]] = [h] if return_trajectory else None
        all_logits_list: Optional[List[Tensor]] = [] if return_all_logits else None
        aux_list: Optional[List[Tensor]] = [] if self.aux_head is not None else None
        step_norms: List[Tensor] = []
        helicities: List[Tensor] = []
        elsasser_errs: List[Tensor] = []
        A_vec: Optional[Tensor] = None
        I0_ref = I0 if I0.dtype == torch.float64 else I0.float()

        use_halt = (halt_tol is not None) and (not self.training) and (num_loops > 0)
        halted: Optional[Tensor] = torch.zeros((Bsz,), device=h.device, dtype=torch.bool) if use_halt else None
        halt_steps: Optional[Tensor] = torch.full((Bsz,), num_loops, device=h.device, dtype=torch.long) if use_halt else None
        frozen_h: Optional[Tensor] = None
        frozen_A: Optional[Tensor] = None

        for step in range(num_loops):
            h_prev = h
            if step_inputs is not None:
                ext_fields = raw_blk.project_coil(self._encode_unit_rms(step_inputs[step]))
            else:
                ext_fields = static_ext

            h, A_vec, I_next = self.loop_block(
                h,
                ext_fields,
                I0,
                rope=rope_active,
                pos_ids=pos_ids,
                edge_bias=edge_bias,
                causal=causal,
            )
            step_norms.append(torch.linalg.vector_norm((h - h_prev).float(), dim=-1).mean())
            helicities.append(self._helicity_abs_mean(h, A_vec))
            if not causal:
                elsasser_errs.append((I_next.to(I0_ref.dtype) - I0_ref).abs().max())

            h_out = h
            A_out = A_vec
            if use_halt and halted is not None and halt_steps is not None:
                step_idx = step + 1
                if step_idx >= halt_min_loops:
                    diff_f = torch.linalg.vector_norm((h - h_prev).float().flatten(1), dim=1)
                    norm_f = torch.linalg.vector_norm(h.float().flatten(1), dim=1) + 1e-8
                    rel_delta = diff_f / norm_f
                    newly_halted = (~halted) & (rel_delta < float(halt_tol))
                    if newly_halted.any():
                        if frozen_h is None:
                            frozen_h = h.clone()
                            frozen_A = A_vec.clone()
                        else:
                            frozen_h = torch.where(newly_halted.view(Bsz, 1, 1), h, frozen_h)
                            if frozen_A is not None:
                                frozen_A = torch.where(newly_halted.view(Bsz, 1, 1, 1), A_vec, frozen_A)
                        halt_steps = torch.where(newly_halted, torch.full_like(halt_steps, step_idx), halt_steps)
                        halted = halted | newly_halted
                if frozen_h is not None:
                    h_out = torch.where(halted.view(Bsz, 1, 1), frozen_h, h)
                    if frozen_A is not None:
                        A_out = torch.where(halted.view(Bsz, 1, 1, 1), frozen_A, A_vec)

            if traj is not None:
                traj.append(h_out)
            if all_logits_list is not None:
                all_logits_list.append(self._readout(h_out, A_out))
            if aux_list is not None:
                aux_list.append(self.aux_head(self._readout_features(h_out, A_out).mean(dim=1)))

            if use_halt and halted is not None and halted.all():
                break

        h_final = torch.where(halted.view(Bsz, 1, 1), frozen_h, h) if (use_halt and halted is not None and frozen_h is not None) else h
        A_final = (
            torch.where(halted.view(Bsz, 1, 1, 1), frozen_A, A_vec)
            if (use_halt and halted is not None and frozen_A is not None and A_vec is not None)
            else A_vec
        )
        logits = (
            all_logits_list[-1]
            if (all_logits_list is not None and len(all_logits_list) > 0)
            else self._readout(h_final, A_final)
        )
        metrics: Dict[str, Tensor] = {}
        if step_norms:
            metrics["step_norm"] = torch.stack(step_norms, dim=0)
            metrics["helicity_abs_mean"] = torch.stack(helicities, dim=0)
            if elsasser_errs:
                metrics["elsasser_err"] = torch.stack(elsasser_errs, dim=0)
        if use_halt and halted is not None and halt_steps is not None:
            metrics["halt_steps"] = halt_steps
            metrics["mean_loops_used"] = halt_steps.float().mean()
            metrics["halt_frac"] = (halt_steps < num_loops).float().mean()
            metrics["converged_frac"] = halted.float().mean()
        return LoopOutput(
            logits=logits,
            all_logits=torch.stack(all_logits_list, dim=0) if (all_logits_list is not None and len(all_logits_list) > 0) else None,
            trajectory=torch.stack(traj, dim=0) if traj is not None else None,
            aux_logits=torch.stack(aux_list, dim=0) if (aux_list is not None and len(aux_list) > 0) else None,
            aux_metrics=metrics,
        )

    def forward_from_state(
        self,
        z0: Tensor,
        num_loops: int,
        *,
        x0: Optional[Tensor] = None,
        injection: bool = True,
        pos_ids: Optional[Tensor] = None,
        causal: bool = False,
        edge_attr: Optional[Tensor] = None,
    ) -> LoopOutput:
        raw_blk = self._raw_loop_block
        h = z0
        edge_bias = self.edge_emb(edge_attr) if (self.edge_emb is not None and edge_attr is not None) else None
        rope_active = self._select_rope(pos_ids, edge_attr)
        ref_x = x0 if x0 is not None else z0
        if raw_blk.geom_fp32 and torch.is_autocast_enabled():
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                I0 = raw_blk.precompute_I0(ref_x[..., : self.d_half].float(), causal=causal)
        else:
            I0 = raw_blk.precompute_I0(ref_x[..., : self.d_half], causal=causal)
        ext_fields = raw_blk.project_coil(ref_x) if injection else None

        traj = [h]
        step_norms: List[Tensor] = []
        helicities: List[Tensor] = []
        elsasser_errs: List[Tensor] = []
        A_vec: Optional[Tensor] = None
        I0_ref = I0 if I0.dtype == torch.float64 else I0.float()
        for _ in range(num_loops):
            h_prev = h
            h, A_vec, I_next = self.loop_block(
                h,
                ext_fields,
                I0,
                rope=rope_active,
                pos_ids=pos_ids,
                edge_bias=edge_bias,
                causal=causal,
            )
            traj.append(h)
            step_norms.append(torch.linalg.vector_norm((h - h_prev).float(), dim=-1).mean())
            helicities.append(self._helicity_abs_mean(h, A_vec))
            if not causal:
                elsasser_errs.append((I_next.to(I0_ref.dtype) - I0_ref).abs().max())

        metrics: Dict[str, Tensor] = {}
        if step_norms:
            metrics["step_norm"] = torch.stack(step_norms, dim=0)
            metrics["helicity_abs_mean"] = torch.stack(helicities, dim=0)
            if elsasser_errs:
                metrics["elsasser_err"] = torch.stack(elsasser_errs, dim=0)
        return LoopOutput(
            logits=self._readout(h, A_vec),
            trajectory=torch.stack(traj, dim=0),
            aux_metrics=metrics,
        )
