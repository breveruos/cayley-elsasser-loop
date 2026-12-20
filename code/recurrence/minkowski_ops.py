"""Exp 8: Minkowskian Spacetime Algebra & Hyperbolic Wave Loop Models (Zero-LN).

Three surgical Minkowskian lifts built directly on exp7 CandFSurgicalHybridModel:
  1. Mink1_Cl12: Exact 2-sign metric flip in the 1/sqrt(8)-scaled Clifford FFN from
     Euclidean Cl(3,0) (+,+,+) to Minkowskian Cl(1,2) (+,-,-).
  2. Mink2_SL2C: Unified Cl+(1,3) = SL(2,C) Lorentz rotor (compact Cayley SO(3) rotation +
     dissipation-capped bounded hyperbolic Lorentz boost |beta| = beta_max * tanh(||phi||) < 1)
     on the u spinor stream + Cl(1,2) FFN. Preserves Minkowski quadratic form t^2 - x^2 - y^2 - z^2
     identically (<1e-13 in fp64) and guarantees bounded 200-step Zero-LN stability.
  3. Mink3_DiracWave: First-order hyperbolic Dirac-Maxwell / Alfven Stormer-Verlet leapfrog
     coupling between B and u via the symmetric curl operator C = Omega (x) J under strict CFL
     bound (c < 2) + Cl(1,2) FFN.

Strictly Zero-LN: ZERO LayerNorm, RMSNorm, BatchNorm, F.normalize, or hard clamp inside loop_block.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

LAB_ROOT = Path(__file__).resolve().parent
EXP6_ROOT = Path(__file__).resolve().parent
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))
if str(EXP6_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP6_ROOT))

from plasma_models.plasma_elsasser import dirac_chirality_swap_u
from plasma_models.plasma_elsasser import quat_left_boris_double
from plasma_models.protocol import (
    EdgeBiasEncoder,
    InputEncoder,
    LoopModel,
    LoopOutput,
    RotaryEmbedding,
)

INV_SQRT8: float = 1.0 / math.sqrt(8.0)


# ==============================================================================
# 1. Exact Clifford Cayley Tables: Cl(3,0) (+,+,+) vs Cl(1,2) (+,-,-)
# ==============================================================================

def build_cayley_table(metric: Tuple[float, float, float]) -> Tensor:
    """Build exact [8, 8, 8] Cayley table C[p, q, k] for Cl(p,q) in 3D with diagonal metric.

    Basis blades (matching exp6/exp7 ordering):
      0: 1        (scalar)
      1: e0       (metric[0])
      2: e1       (metric[1])
      3: e2       (metric[2])
      4: e1 e2    (spatial rotation bivector in Cl(1,2), squares to -m1*m2)
      5: e2 e0    (boost bivector in Cl(1,2), squares to -m2*m0)
      6: e0 e1    (boost bivector in Cl(1,2), squares to -m0*m1)
      7: e0 e1 e2 (pseudoscalar I)
    """
    blades = [(), (0,), (1,), (2,), (1, 2), (2, 0), (0, 1), (0, 1, 2)]
    canon_map = {
        (): (0, 1.0),
        (0,): (1, 1.0),
        (1,): (2, 1.0),
        (2,): (3, 1.0),
        (1, 2): (4, 1.0),
        (2, 1): (4, -1.0),
        (2, 0): (5, 1.0),
        (0, 2): (5, -1.0),
        (0, 1): (6, 1.0),
        (1, 0): (6, -1.0),
        (0, 1, 2): (7, 1.0),
    }

    def _mul_blades(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, float]:
        seq = list(a) + list(b)
        sign = 1.0
        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(seq) - 1:
                if seq[i] == seq[i + 1]:
                    sign *= metric[seq[i]]
                    del seq[i : i + 2]
                    changed = True
                elif seq[i] > seq[i + 1]:
                    seq[i], seq[i + 1] = seq[i + 1], seq[i]
                    sign = -sign
                    changed = True
                    i += 1
                else:
                    i += 1
        idx, csign = canon_map[tuple(seq)]
        return idx, sign * csign

    C = torch.zeros((8, 8, 8), dtype=torch.float64)
    for p, bp in enumerate(blades):
        for q, bq in enumerate(blades):
            k, sgn = _mul_blades(bp, bq)
            C[p, q, k] = sgn
    return C


CAYLEY_30_F64: Tensor = build_cayley_table((1.0, 1.0, 1.0))
CAYLEY_12_F64: Tensor = build_cayley_table((1.0, -1.0, -1.0))
CAYLEY_30: Tensor = CAYLEY_30_F64.to(torch.float32)
CAYLEY_12: Tensor = CAYLEY_12_F64.to(torch.float32)


class ScaledCliffordLinear(nn.Module):
    """Exact 1/sqrt(8)-scaled 3D Clifford left-multiplication linear layer (Cl(3,0) or Cl(1,2))."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        gain: float = 1.0,
        signature: str = "cl12",
    ) -> None:
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.signature = signature
        self.weight = nn.Parameter(torch.empty(c_out, c_in, 8))
        base_c = CAYLEY_12 if signature == "cl12" else CAYLEY_30
        self.register_buffer("cayley", base_c.clone(), persistent=False)
        if gain == 0.0:
            nn.init.zeros_(self.weight)
        else:
            nn.init.normal_(self.weight, mean=0.0, std=gain / math.sqrt(float(c_in)))

    def weight_matrix(self, dtype: torch.dtype) -> Tensor:
        W = self.weight.to(dtype=dtype)
        C = self.cayley.to(dtype=dtype)
        M = torch.einsum("oip,pqk->okiq", W, C) * INV_SQRT8
        return M.reshape(8 * self.c_out, 8 * self.c_in)

    def forward(self, x: Tensor, cached_M: Optional[Tensor] = None) -> Tensor:
        orig_shape = x.shape[:-2]
        M = self.weight_matrix(x.dtype) if cached_M is None else cached_M
        y = F.linear(x.reshape(-1, 8 * self.c_in), M)
        return y.reshape(*orig_shape, self.c_out, 8)


# ==============================================================================
# 2. Exact Cl+(1,3) = SL(2,C) Lorentz Rotor (Rotation + Bounded Boost)
# ==============================================================================

def _cross3(a: Tensor, b: Tensor) -> Tensor:
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return torch.stack((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0), dim=-1)


def cayley_so3_double_rotate(r: Tensor, t: Tensor) -> Tensor:
    """Exact double-angle Cayley SO(3) rotation on R^3 (norm-preserving to machine precision)."""
    t2 = (t * t).sum(dim=-1, keepdim=True)
    scale = 2.0 / (1.0 + t2)
    r1 = r + scale * _cross3(t, r + _cross3(t, r))
    r2 = r1 + scale * _cross3(t, r1 + _cross3(t, r1))
    return r2


def smooth_bounded_velocity(phi: Tensor, beta_max: Tensor | float) -> Tensor:
    """SO(3)-equivariant smooth bounded 3-velocity beta with ||beta|| = beta_max * tanh(||phi||) < 1."""
    r2 = (phi * phi).sum(dim=-1, keepdim=True)
    eps_th = 1e-12 if phi.dtype == torch.float64 else 1e-6
    safe_r = torch.sqrt(torch.where(r2 > eps_th, r2, torch.ones_like(r2)))
    ratio = torch.where(r2 > eps_th, torch.tanh(safe_r) / safe_r, 1.0 - r2 / 3.0)
    return beta_max * ratio * phi


def lorentz_sl2c_4vec_step(
    x_4d: Tensor,
    theta_3d: Tensor,
    phi_3d: Tensor,
    beta_max: Tensor | float,
) -> Tensor:
    """Exact Cl+(1,3) = SL(2,C) proper orthochronous Lorentz transformation on Minkowski 4-vectors.

    Polar decomposition R = L(beta) * U(theta) in Spin+(1,3) = SL(2,C):
      1. Compact spatial SO(3) rotation U(theta) on r = (x, y, z) (leaves t fixed).
      2. Pure hyperbolic Lorentz boost L(beta) with ||beta|| = beta_max * tanh(||phi||) < 1:
           t_out = gamma * (t + beta . r_rot)
           r_out = r_rot + (gamma^2 / (gamma + 1)) * (beta . r_rot) * beta + gamma * t * beta
    Preserves Minkowski quadratic form Q(x) = t^2 - x^2 - y^2 - z^2 to < 1e-14 (fp64).
    """
    t = x_4d[..., 0:1]
    r = x_4d[..., 1:4]
    r_rot = cayley_so3_double_rotate(r, theta_3d)
    beta = smooth_bounded_velocity(phi_3d, beta_max)
    beta_sq = (beta * beta).sum(dim=-1, keepdim=True)
    gamma = torch.rsqrt(1.0 - beta_sq)
    b_dot_r = (beta * r_rot).sum(dim=-1, keepdim=True)
    t_out = gamma * (t + b_dot_r)
    c_par = (gamma * gamma) / (gamma + 1.0)
    r_out = r_rot + (c_par * b_dot_r + gamma * t) * beta
    return torch.cat((t_out, r_out), dim=-1)


# ==============================================================================
# 3. Exact First-Order Hyperbolic Dirac-Maxwell / Alfven Leapfrog Step
# ==============================================================================

def dirac_maxwell_leapfrog_step(
    B_2d: Tensor,
    u_2d: Tensor,
    Omega: Tensor,
    c_wave: Tensor,
    apply_curl_fn: Any,
) -> Tuple[Tensor, Tensor]:
    """Exact Stormer-Verlet / Yee leapfrog step for first-order hyperbolic wave system:
         dB/dt = +c * C(u),   du/dt = -c * C(B)
    where C = Omega (x) J is symmetric with ||C||_2 <= 1 (bidir Schur normalization).
    Exact CFL stability condition: c * ||C||_2 < 2 (det(G) == 1 identically, |tr(G)| <= 2).
    """
    c_half = 0.5 * c_wave
    B_half = B_2d + c_half * apply_curl_fn(u_2d, Omega)
    u_next = u_2d - c_wave * apply_curl_fn(B_half, Omega)
    B_next = B_half + c_half * apply_curl_fn(u_next, Omega)
    return B_next, u_next


# ==============================================================================
# 4. Unified Minkowski Hybrid Block & Model (Zero-LN)
# ==============================================================================

class MinkowskiHybridBlock(nn.Module):
    """Surgical Minkowskian Lift of CandFSurgicalHybridBlock (Zero-LN)."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        h_ff: int = 544,
        *,
        variant: str = "Mink1_Cl12",
        c_q: float = 10.0,
        c_s: float = 8.0,
        geom_fp32: bool = True,
        b_attn_frac: float = 0.50,
        use_lowrank_ext: bool = True,
        r_ext: Optional[int] = None,
        use_diag_anchor: bool = True,
        c_wave_max: float = 0.85,
        boost_cap_ratio: float = 0.45,
    ) -> None:
        super().__init__()
        if variant not in ("Mink1_Cl12", "Mink2_SL2C", "Mink3_DiracWave", "Ref_Cl30"):
            raise ValueError(f"Unknown variant {variant!r}")
        if d_model % 32 != 0 or (d_model // 4) % n_heads != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by 32 and (d_model//4) divisible by n_heads={n_heads}"
            )
        if h_ff % 8 != 0 or d_model % 8 != 0:
            raise ValueError(f"Clifford FFN requires d_model%8==0 and h_ff%8==0, got d={d_model}, h_ff={h_ff}")

        self.variant = variant
        self.use_sl2c = (variant == "Mink2_SL2C")
        self.use_dirac_wave = (variant == "Mink3_DiracWave")
        self.ffn_signature = "cl30" if variant == "Ref_Cl30" else "cl12"

        self.d = d_model
        self.d_model = d_model
        self.H = n_heads
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.K = d_model // 4
        self.d_half = d_model // 2
        self.Kh = self.K // n_heads
        self.n_spin_u = self.d_half // 4
        self.Mu = self.n_spin_u // 2
        self.n_fast_pairs = (3 * self.Mu) // 4
        self.n_slow_pairs = self.Mu - self.n_fast_pairs
        self.u_fast_dim = 8 * self.n_fast_pairs
        self.u_slow_dim = 8 * self.n_slow_pairs
        self.h_ff = h_ff

        self.n_boost_out = (3 * self.n_spin_u) if self.use_sl2c else 0
        self.out_ebs = d_model + 3 * self.K + self.Mu + self.n_boost_out

        self.c_q = float(c_q)
        self.c_s = float(c_s)
        self.au_min = 0.002
        self.au_max = 0.60
        self.geom_fp32 = geom_fp32
        self.b_attn_frac = float(b_attn_frac)
        self.use_lowrank_ext = bool(use_lowrank_ext)
        self.r_ext = int(r_ext) if r_ext is not None else max(8, d_model // 8)
        self.use_diag_anchor = bool(use_diag_anchor)
        self.c_wave_max = float(c_wave_max)
        self.boost_cap_ratio = float(boost_cap_ratio)

        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.Wo_ebs = nn.Linear(d_model, self.out_ebs, bias=False)

        if self.use_lowrank_ext:
            self.Wext_V = nn.Linear(d_model, self.r_ext, bias=False)
            self.Wext_U_E = nn.Linear(self.r_ext, d_model, bias=False)
            self.Wext_U_B = nn.Linear(self.r_ext, 3 * self.K, bias=False)
            self.Wext_U_s = nn.Linear(self.r_ext, self.Mu, bias=False)
            if self.use_sl2c:
                self.Wext_U_L = nn.Linear(self.r_ext, self.n_boost_out, bias=False)
            else:
                self.Wext_U_L = None
            if self.use_diag_anchor:
                self.g_diag_ext = nn.Parameter(torch.ones(d_model))
            else:
                self.register_parameter("g_diag_ext", None)
        else:
            self.Wext_ebs = nn.Linear(d_model, self.out_ebs, bias=False)
            self.register_parameter("g_diag_ext", None)
            self.Wext_U_L = None

        self.c_in_ff = (3 * self.d_half) // 8
        self.c_ff = h_ff // 8
        self.c_out_E = d_model // 8
        self.c_out_B = (3 * self.K) // 8
        self.c_out_s = (self.Mu + 7) // 8
        self.W_gate = ScaledCliffordLinear(self.c_in_ff, self.c_ff, gain=1.0, signature=self.ffn_signature)
        self.W_up = ScaledCliffordLinear(self.c_in_ff, self.c_ff, gain=1.0, signature=self.ffn_signature)
        self.W2_E = ScaledCliffordLinear(self.c_ff, self.c_out_E, gain=0.85, signature=self.ffn_signature)
        self.W2_B = ScaledCliffordLinear(self.c_ff, self.c_out_B, gain=0.50, signature=self.ffn_signature)
        self.W2_s = ScaledCliffordLinear(self.c_ff, self.c_out_s, gain=0.50, signature=self.ffn_signature)
        if self.use_sl2c:
            self.c_out_L = (self.n_boost_out + 7) // 8
            self.W2_L = ScaledCliffordLinear(self.c_ff, self.c_out_L, gain=0.35, signature=self.ffn_signature)
        else:
            self.c_out_L = 0
            self.W2_L = None

        self.vlasov_conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, bias=False)
        self.vlasov_g = nn.Parameter(torch.full((1, 1, d_model), 0.25))

        e1_init = torch.logspace(math.log10(0.25), math.log10(0.45), self.d_half)
        e2_init = torch.logspace(math.log10(0.18), math.log10(0.32), self.d_half)
        self.eta_B1_raw = nn.Parameter(torch.log((e1_init - 0.10) / (0.70 - e1_init)))
        self.eta_B2_raw = nn.Parameter(torch.log((e2_init - 0.08) / (0.60 - e2_init)))
        self.b_B1_raw = nn.Parameter(torch.full((self.d_half,), math.log(0.65 / (1.5 - 0.65))))
        self.b_B2_raw = nn.Parameter(torch.full((self.d_half,), math.log(0.20 / (1.5 - 0.20))))
        self.gamma_H_raw = nn.Parameter(torch.full((self.K,), math.log(0.35 / (0.60 - 0.35))))
        self.mu_raw = nn.Parameter(torch.full((self.K,), math.atanh(0.25 / 0.45)))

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

        if self.use_dirac_wave:
            c_init_p = 0.32 / self.c_wave_max
            self.c_wave_raw = nn.Parameter(
                torch.full((self.K,), math.log(c_init_p / (1.0 - c_init_p)))
            )
            self.register_parameter("w_alf_raw", None)
        else:
            self.w_alf_raw = nn.Parameter(torch.randn(self.K) * 0.15)
            self.register_parameter("c_wave_raw", None)

        wB_logit = math.log(0.6 / (3.0 - 0.6))
        ws_logit = math.log(0.6 / (3.0 - 0.6))
        self.wB1_raw = nn.Parameter(torch.full((self.K,), wB_logit))
        self.wB2_raw = nn.Parameter(torch.full((self.K,), wB_logit))
        self.wB_ext_raw = nn.Parameter(torch.full((self.K,), math.log(0.75 / (1.5 - 0.75))))
        self.ws1_raw = nn.Parameter(torch.full((self.Mu,), ws_logit))
        self.ws2_raw = nn.Parameter(torch.full((self.Mu,), ws_logit))
        self.ws_ext_raw = nn.Parameter(torch.full((self.Mu,), math.log(0.75 / (2.0 - 0.75))))

        if self.use_sl2c:
            wL_logit = math.log(0.55 / 0.45)
            self.wL1_raw = nn.Parameter(torch.full((self.n_spin_u,), wL_logit))
            self.wL2_raw = nn.Parameter(torch.full((self.n_spin_u,), wL_logit))
            self.wL_ext_raw = nn.Parameter(torch.full((self.n_spin_u,), math.log(0.35 / 0.65)))
        else:
            self.register_parameter("wL1_raw", None)
            self.register_parameter("wL2_raw", None)
            self.register_parameter("wL_ext_raw", None)

        self._init_weights()

    def _init_weights(self) -> None:
        d = self.d_model
        with torch.no_grad():
            if abs(self.b_attn_frac - 0.5) < 1e-6:
                for i in range(3):
                    nn.init.xavier_normal_(self.Wqkv.weight[i * d : (i + 1) * d], gain=1.0)
            else:
                g_B = math.sqrt(2.0 * self.b_attn_frac)
                g_u = math.sqrt(2.0 * (1.0 - self.b_attn_frac))
                std_base = 1.0 / math.sqrt(float(d))
                for i in range(2):
                    w_sl = self.Wqkv.weight[i * d : (i + 1) * d]
                    nn.init.normal_(w_sl[:, : self.d_half], mean=0.0, std=g_B * std_base)
                    nn.init.normal_(w_sl[:, self.d_half :], mean=0.0, std=g_u * std_base)
                nn.init.xavier_normal_(self.Wqkv.weight[2 * d : 3 * d], gain=1.0)

            nn.init.xavier_normal_(self.Wo_ebs.weight[:d], gain=1.0)
            nn.init.xavier_normal_(self.Wo_ebs.weight[d:], gain=0.5)

            if self.use_lowrank_ext:
                nn.init.orthogonal_(self.Wext_V.weight)
                nn.init.zeros_(self.Wext_U_E.weight)
                nn.init.zeros_(self.Wext_U_B.weight)
                nn.init.zeros_(self.Wext_U_s.weight)
                if self.Wext_U_L is not None:
                    nn.init.zeros_(self.Wext_U_L.weight)
            else:
                nn.init.orthogonal_(self.Wext_ebs.weight[:d])
                nn.init.zeros_(self.Wext_ebs.weight[d:])

            nn.init.normal_(self.vlasov_conv.weight, std=0.08)

    def precompute_ffn_weights(self, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        M_gu = torch.cat(
            (self.W_gate.weight_matrix(dtype), self.W_up.weight_matrix(dtype)),
            dim=0,
        )
        parts = [
            self.W2_E.weight_matrix(dtype),
            self.W2_B.weight_matrix(dtype),
            self.W2_s.weight_matrix(dtype)[: self.Mu],
        ]
        if self.use_sl2c and self.W2_L is not None:
            parts.append(self.W2_L.weight_matrix(dtype)[: self.n_boost_out])
        M_w2 = torch.cat(parts, dim=0)
        return M_gu, M_w2

    def project_coil(self, u: Tensor) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
        Bsz, N, _ = u.shape
        d = self.d_model
        if self.use_lowrank_ext:
            z_lr = self.Wext_V(u)
            e_lr = self.Wext_U_E(z_lr)
            if self.g_diag_ext is not None:
                e_raw = self.g_diag_ext.to(u.dtype).view(1, 1, d) * u + e_lr
            else:
                e_raw = e_lr
            b_raw = self.Wext_U_B(z_lr)
            s_raw = self.Wext_U_s(z_lr)
            l_raw = self.Wext_U_L(z_lr) if self.Wext_U_L is not None else None
        else:
            ext = self.Wext_ebs(u)
            e_raw = ext[..., :d]
            b_raw = ext[..., d : d + 3 * self.K]
            s_raw = ext[..., d + 3 * self.K : d + 3 * self.K + self.Mu]
            l_raw = ext[..., d + 3 * self.K + self.Mu :] if self.use_sl2c else None

        if self.geom_fp32 and torch.is_autocast_enabled():
            with torch.amp.autocast(device_type=u.device.type, enabled=False):
                wB_ext = (1.5 * torch.sigmoid(self.wB_ext_raw.float())).view(1, 1, self.K, 1)
                ws_ext = (2.0 * torch.sigmoid(self.ws_ext_raw.float())).view(1, 1, self.Mu, 1)
                E_ext = e_raw.float()
                t_ext = wB_ext * torch.tanh(b_raw.float()).reshape(Bsz, N, self.K, 3)
                s_ext = ws_ext * torch.tanh(s_raw.float()).reshape(Bsz, N, self.Mu, 1)
                if l_raw is not None:
                    wL_ext = (1.0 * torch.sigmoid(self.wL_ext_raw.float())).view(1, 1, self.n_spin_u, 1)
                    phi_ext = wL_ext * l_raw.float().reshape(Bsz, N, self.n_spin_u, 3)
                else:
                    phi_ext = None
            return E_ext, t_ext, s_ext, phi_ext

        dtype = e_raw.dtype
        wB_ext = (1.5 * torch.sigmoid(self.wB_ext_raw.to(dtype))).view(1, 1, self.K, 1)
        ws_ext = (2.0 * torch.sigmoid(self.ws_ext_raw.to(dtype))).view(1, 1, self.Mu, 1)
        E_ext = e_raw
        t_ext = wB_ext * torch.tanh(b_raw).reshape(Bsz, N, self.K, 3)
        s_ext = ws_ext * torch.tanh(s_raw).reshape(Bsz, N, self.Mu, 1)
        if l_raw is not None:
            wL_ext = (1.0 * torch.sigmoid(self.wL_ext_raw.to(dtype))).view(1, 1, self.n_spin_u, 1)
            phi_ext = wL_ext * l_raw.reshape(Bsz, N, self.n_spin_u, 3)
        else:
            phi_ext = None
        return E_ext, t_ext, s_ext, phi_ext

    def precompute_I0(self, B0_flat: Tensor, causal: bool) -> Tensor:
        Bsz, N, _ = B0_flat.shape
        b2 = (B0_flat.reshape(Bsz, N, self.K, 2).pow(2)).sum(dim=-1)
        if not causal:
            return 0.5 * b2.mean(dim=1)
        return 0.5 * b2.mean(dim=-1)

    def _compute_omega(self, P: Tensor, causal: bool) -> Tensor:
        N = P.shape[-1]
        if not causal:
            col_sum = P.sum(dim=-2, keepdim=True)
            M = P / (1.0 + col_sum)
            return 0.5 * (M - M.transpose(-1, -2))
        mask = torch.tril(torch.ones((N, N), device=P.device, dtype=P.dtype), diagonal=-1)
        return P * mask

    def _apply_curl(self, X_2d: Tensor, Omega: Tensor) -> Tensor:
        Bsz, N, K, _ = X_2d.shape
        Xh = X_2d.reshape(Bsz, N, self.H, self.Kh, 2)
        JXh = torch.stack((Xh[..., 1], -Xh[..., 0]), dim=-1).permute(0, 2, 1, 3, 4)
        Ah = torch.matmul(Omega, JXh.reshape(Bsz, self.H, N, 2 * self.Kh))
        return Ah.permute(0, 2, 1, 3).reshape(Bsz, N, K, 2)

    def _elsasser_retract(
        self,
        B_cand: Tensor,
        Omega: Tensor,
        gamma_H: Tensor,
        I_target: Tensor,
        causal: bool,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        eps = 1e-12 if B_cand.dtype == torch.float64 else 1e-6
        A_cand = self._apply_curl(B_cand, Omega)
        b2 = (B_cand * B_cand).sum(dim=-1)
        ba = (B_cand * A_cand).sum(dim=-1)
        gH = gamma_H.view(1, 1, self.K)

        if not causal:
            I_cur = 0.5 * (b2 + gH * ba).mean(dim=1)
            scale = torch.sqrt((I_target + eps) / (I_cur + eps))
            s_view = scale.unsqueeze(1).unsqueeze(-1)
            B_ret = s_view * B_cand
            A_ret = s_view * A_cand
            I_after = 0.5 * (
                (B_ret * B_ret).sum(dim=-1) + gH * (B_ret * A_ret).sum(dim=-1)
            ).mean(dim=1)
            return B_ret, A_ret, I_after

        a2 = (A_cand * A_cand).sum(dim=-1)
        hel_dens = (2.0 * b2 * ba) / (b2 + a2 + eps)
        I_cur = 0.5 * (b2 + gH * hel_dens).mean(dim=-1)
        scale = torch.sqrt((I_target + eps) / (I_cur + eps))
        B_ret = scale.unsqueeze(-1).unsqueeze(-1) * B_cand
        A_ret = self._apply_curl(B_ret, Omega)
        return B_ret, A_ret, I_cur

    def _pair_rates_u(self, au: Tensor) -> Tensor:
        au_spin = au.view(self.n_spin_u, 4).mean(dim=-1)
        nf = self.n_fast_pairs
        fe = 2 * nf
        sm = fe + self.n_slow_pairs
        fast_pair = 0.5 * (au_spin[:nf] + au_spin[nf:fe])
        slow_pair = 0.5 * (au_spin[fe:sm] + au_spin[sm:])
        return torch.cat((fast_pair, slow_pair), dim=0).view(1, 1, self.Mu, 1)

    def _apply_rotors(
        self,
        h: Tensor,
        t_rot: Tensor,
        s_sw: Tensor,
        phi_boost: Optional[Tensor],
        beta_max_u: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor]:
        Bsz, N, d = h.shape
        if not self.use_sl2c:
            h_rot = quat_left_boris_double(h.reshape(Bsz, N, self.K, 4), t_rot).reshape(Bsz, N, d)
            B_rot = h_rot[..., : self.d_half]
            u_sw = dirac_chirality_swap_u(
                h_rot[..., self.d_half :].reshape(Bsz, N, self.n_spin_u, 4), s_sw
            ).reshape(Bsz, N, self.d_half)
            return B_rot, u_sw

        nB = self.K // 2
        B_4d = h[..., : self.d_half].reshape(Bsz, N, nB, 4)
        u_4d = h[..., self.d_half :].reshape(Bsz, N, self.n_spin_u, 4)
        B_rot = quat_left_boris_double(B_4d, t_rot[..., :nB, :]).reshape(Bsz, N, self.d_half)
        assert phi_boost is not None and beta_max_u is not None
        u_lor = lorentz_sl2c_4vec_step(u_4d, t_rot[..., nB:, :], phi_boost, beta_max_u)
        u_sw = dirac_chirality_swap_u(u_lor, s_sw).reshape(Bsz, N, self.d_half)
        return B_rot, u_sw

    def _substep1_geom(
        self,
        h: Tensor,
        P: Tensor,
        ebs1: Tensor,
        v_adv: Optional[Tensor],
        E_ext: Optional[Tensor],
        t_ext: Optional[Tensor],
        s_ext: Optional[Tensor],
        phi_ext: Optional[Tensor],
        I0: Tensor,
        causal: bool,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        Bsz, N, d = h.shape
        dtype = h.dtype

        eta_B1 = 0.10 + 0.60 * torch.sigmoid(self.eta_B1_raw.to(dtype))
        au1 = self.au_min + (self.au_max - self.au_min) * torch.sigmoid(self.a_u1.to(dtype))
        rate1_K = torch.cat((eta_B1, au1), dim=0).view(self.K, 4).mean(dim=-1).view(1, 1, self.K, 1)
        au1_Mu = self._pair_rates_u(au1)

        gamma_H = 0.60 * torch.sigmoid(self.gamma_H_raw.to(dtype))
        mu = (0.45 * torch.tanh(self.mu_raw.to(dtype))).view(1, 1, self.K, 1)
        wB1 = (3.0 * torch.sigmoid(self.wB1_raw.to(dtype))).view(1, 1, self.K, 1)
        ws1 = (3.0 * torch.sigmoid(self.ws1_raw.to(dtype))).view(1, 1, self.Mu, 1)

        Omega = self._compute_omega(P.to(dtype), causal=causal)

        E1_raw = ebs1[..., :d]
        if v_adv is not None:
            E1_raw = E1_raw + self.vlasov_g.to(dtype) * v_adv
        F_B1 = E1_raw[..., : self.d_half]
        F_u1 = E1_raw[..., self.d_half :]

        t1 = 0.25 * rate1_K * wB1 * torch.tanh(ebs1[..., d : d + 3 * self.K]).reshape(Bsz, N, self.K, 3)
        s1 = 0.50 * au1_Mu * ws1 * torch.tanh(
            ebs1[..., d + 3 * self.K : d + 3 * self.K + self.Mu]
        ).reshape(Bsz, N, self.Mu, 1)
        if t_ext is not None:
            t1 = t1 + t_ext.to(dtype)
        if s_ext is not None:
            s1 = s1 + s_ext.to(dtype)

        phi1: Optional[Tensor] = None
        beta_max1: Optional[Tensor] = None
        if self.use_sl2c:
            au1_spin = au1.view(self.n_spin_u, 4).mean(dim=-1).view(1, 1, self.n_spin_u, 1)
            wL1 = (self.boost_cap_ratio * torch.sigmoid(self.wL1_raw.to(dtype))).view(1, 1, self.n_spin_u, 1)
            beta_max1 = wL1 * au1_spin
            phi1 = ebs1[..., d + 3 * self.K + self.Mu :].reshape(Bsz, N, self.n_spin_u, 3)
            if phi_ext is not None:
                phi1 = phi1 + phi_ext.to(dtype)

        B_rot, u_sw1 = self._apply_rotors(h, t1, s1, phi1, beta_max1)

        if self.use_dirac_wave:
            c_w = (self.c_wave_max * torch.sigmoid(self.c_wave_raw.to(dtype))).view(1, 1, self.K, 1)
            if causal:
                au1_k = au1.view(self.K, 2).mean(dim=-1).view(1, 1, self.K, 1)
                c_w = c_w * torch.sqrt(au1_k)
            B_w_2d, u_w_2d = dirac_maxwell_leapfrog_step(
                B_rot.reshape(Bsz, N, self.K, 2),
                u_sw1.reshape(Bsz, N, self.K, 2),
                Omega,
                c_w,
                self._apply_curl,
            )
            B_rot = B_w_2d.reshape(Bsz, N, self.d_half)
            u_sw1 = u_w_2d.reshape(Bsz, N, self.d_half)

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

        if self.use_dirac_wave:
            u_drive1 = self.c_s * torch.tanh(fu1_in / self.c_s)
        else:
            w_alf = (0.45 * torch.tanh(self.w_alf_raw.to(dtype))).view(1, 1, self.K, 1)
            u_drive1 = self.c_s * torch.tanh(fu1_in / self.c_s) - (w_alf * A_mid_2d).reshape(Bsz, N, self.d_half)

        au1_v = au1.view(1, 1, self.d_half)
        u_mid = (1.0 - au1_v) * u_sw1 + au1_v * u_drive1

        h_mid = torch.cat((B_mid, u_mid), dim=-1)
        return h_mid, A_mid_2d, Omega

    def _substep2_geom(
        self,
        h_mid: Tensor,
        ebs2: Tensor,
        Omega: Tensor,
        E_ext: Optional[Tensor],
        I0: Tensor,
        causal: bool,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        Bsz, N, d = h_mid.shape
        dtype = h_mid.dtype

        eta_B2 = 0.08 + 0.52 * torch.sigmoid(self.eta_B2_raw.to(dtype))
        au2 = self.au_min + (self.au_max - self.au_min) * torch.sigmoid(self.a_u2.to(dtype))
        rate2_K = torch.cat((eta_B2, au2), dim=0).view(self.K, 4).mean(dim=-1).view(1, 1, self.K, 1)
        au2_Mu = self._pair_rates_u(au2)
        gamma_H = 0.60 * torch.sigmoid(self.gamma_H_raw.to(dtype))
        wB2 = (3.0 * torch.sigmoid(self.wB2_raw.to(dtype))).view(1, 1, self.K, 1)
        ws2 = (3.0 * torch.sigmoid(self.ws2_raw.to(dtype))).view(1, 1, self.Mu, 1)

        F_B2 = ebs2[..., : self.d_half]
        F_u2 = ebs2[..., self.d_half : d]
        t2 = 0.25 * rate2_K * wB2 * torch.tanh(ebs2[..., d : d + 3 * self.K]).reshape(Bsz, N, self.K, 3)
        s2 = 0.50 * au2_Mu * ws2 * torch.tanh(
            ebs2[..., d + 3 * self.K : d + 3 * self.K + self.Mu]
        ).reshape(Bsz, N, self.Mu, 1)

        phi2: Optional[Tensor] = None
        beta_max2: Optional[Tensor] = None
        if self.use_sl2c:
            au2_spin = au2.view(self.n_spin_u, 4).mean(dim=-1).view(1, 1, self.n_spin_u, 1)
            wL2 = (self.boost_cap_ratio * torch.sigmoid(self.wL2_raw.to(dtype))).view(1, 1, self.n_spin_u, 1)
            beta_max2 = wL2 * au2_spin
            phi2 = ebs2[..., d + 3 * self.K + self.Mu :].reshape(Bsz, N, self.n_spin_u, 3)

        B_rot2, u_sw2 = self._apply_rotors(h_mid, t2, s2, phi2, beta_max2)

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
            B_cand2.reshape(Bsz, N, self.K, 2), Omega, gamma_H, I0.to(dtype), causal=causal
        )

        u_drive2 = self.c_s * torch.tanh(fu2_in / self.c_s)
        au2_v = au2.view(1, 1, self.d_half)
        u_next = (1.0 - au2_v) * u_sw2 + au2_v * u_drive2

        h_next = torch.cat((B_next_2d.reshape(Bsz, N, self.d_half), u_next), dim=-1)
        return h_next, A_next_2d, I_next

    def forward(
        self,
        h: Tensor,
        ext_fields: Optional[Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]],
        I0: Tensor,
        ffn_mats: Optional[Tuple[Tensor, Tensor]] = None,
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
            E_ext, t_ext, s_ext, phi_ext = ext_fields
        else:
            E_ext, t_ext, s_ext, phi_ext = None, None, None, None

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
                h_mid_f, A_mid_f, Omega_f = self._substep1_geom(
                    h.float(),
                    P.float(),
                    ebs1.float(),
                    v_adv.float() if v_adv is not None else None,
                    E_ext.float() if E_ext is not None else None,
                    t_ext.float() if t_ext is not None else None,
                    s_ext.float() if s_ext is not None else None,
                    phi_ext.float() if phi_ext is not None else None,
                    I0.float(),
                    causal=causal,
                )
            h_mid = h_mid_f.to(orig_dtype)
            A_mid = A_mid_f.to(orig_dtype)
        else:
            h_mid, A_mid, Omega_f = self._substep1_geom(
                h, P, ebs1, v_adv, E_ext, t_ext, s_ext, phi_ext, I0, causal=causal
            )

        glu_in = torch.cat((h_mid, A_mid.reshape(Bsz, N, self.d_half)), dim=-1)
        if ffn_mats is None:
            mat_dtype = torch.get_autocast_dtype(h.device.type) if torch.is_autocast_enabled() else glu_in.dtype
            M_gu, M_w2 = self.precompute_ffn_weights(mat_dtype)
        else:
            M_gu, M_w2 = ffn_mats
        gu = F.linear(glu_in, M_gu)
        g0, u0 = gu.chunk(2, dim=-1)
        m_hid = F.silu(2.0 * torch.tanh(g0 / 2.0)) * u0
        ebs2 = F.linear(m_hid, M_w2)

        if use_fp32_geom:
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                h_next_f, A_next_f, I_next = self._substep2_geom(
                    h_mid.float(),
                    ebs2.float(),
                    Omega_f,
                    E_ext.float() if E_ext is not None else None,
                    I0.float(),
                    causal=causal,
                )
            h_next = h_next_f.to(orig_dtype)
            A_next = A_next_f.to(orig_dtype)
        else:
            h_next, A_next, I_next = self._substep2_geom(
                h_mid, ebs2, Omega_f, E_ext, I0, causal=causal
            )

        return h_next, A_next, I_next


class MinkowskiHybridModel(LoopModel):
    """Zero-LN Minkowskian Spacetime LoopModel conforming to plasma_loop_lab LoopModel protocol."""

    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        *,
        variant: str = "Mink1_Cl12",
        d_model: int = 128,
        n_heads: int = 4,
        h_ff: int = 544,
        c_q: float = 10.0,
        c_s: float = 8.0,
        use_rope: Optional[bool] = None,
        use_helicity_readout: bool = True,
        geom_fp32: bool = True,
        b_attn_frac: float = 0.50,
        use_lowrank_ext: bool = True,
        r_ext: Optional[int] = None,
        use_diag_anchor: bool = True,
        compile_block: bool = False,
        input_mode: str = "tokens",
        in_features: Optional[int] = None,
        num_edge_types: int = 16,
        aux_classes: int = 0,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.d_model = d_model
        self.d_obs = d_model
        self.n_heads = n_heads
        self.K = d_model // 4
        self.d_half = d_model // 2
        self.zero_ln = True
        self.head_norm = False
        self.use_rope_override = use_rope
        self.use_helicity_readout = use_helicity_readout

        self.encoder = InputEncoder(vocab_size, d_model, input_mode=input_mode, in_features=in_features)
        self.edge_emb = EdgeBiasEncoder(num_edge_types, n_heads) if num_edge_types > 0 else None
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max_seq_len)

        self.loop_block: nn.Module = MinkowskiHybridBlock(
            d_model=d_model,
            n_heads=n_heads,
            h_ff=h_ff,
            variant=variant,
            c_q=c_q,
            c_s=c_s,
            geom_fp32=geom_fp32,
            b_attn_frac=b_attn_frac,
            use_lowrank_ext=use_lowrank_ext,
            r_ext=r_ext,
            use_diag_anchor=use_diag_anchor,
        )

        readout_dim = (d_model + self.d_half) if use_helicity_readout else d_model
        self.head = nn.Linear(readout_dim, out_classes)
        self.aux_head = nn.Linear(readout_dim, aux_classes) if aux_classes > 0 else None

        if compile_block:
            self.enable_block_compile(dynamic=False)

    @property
    def _raw_loop_block(self) -> MinkowskiHybridBlock:
        return getattr(self.loop_block, "_orig_mod", self.loop_block)  # type: ignore[return-value]

    def _encode_unit_rms(self, x: Tensor) -> Tensor:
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
    ) -> LoopOutput:
        raw_blk = self._raw_loop_block
        x0 = self._encode_unit_rms(tokens)
        h = x0
        edge_bias = self.edge_emb(edge_attr) if (self.edge_emb is not None and edge_attr is not None) else None
        rope_active = self._select_rope(pos_ids, edge_attr)

        if raw_blk.geom_fp32 and torch.is_autocast_enabled():
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                I0 = raw_blk.precompute_I0(x0[..., : self.d_half].float(), causal=causal)
        else:
            I0 = raw_blk.precompute_I0(x0[..., : self.d_half], causal=causal)

        static_ext = raw_blk.project_coil(x0) if step_inputs is None else None
        mat_dtype = torch.get_autocast_dtype(h.device.type) if torch.is_autocast_enabled() else h.dtype
        ffn_mats = raw_blk.precompute_ffn_weights(mat_dtype)

        traj: Optional[List[Tensor]] = [h] if return_trajectory else None
        all_logits_list: Optional[List[Tensor]] = [] if return_all_logits else None
        aux_list: Optional[List[Tensor]] = [] if self.aux_head is not None else None
        step_norms: List[Tensor] = []
        helicities: List[Tensor] = []
        elsasser_errs: List[Tensor] = []
        A_vec: Optional[Tensor] = None
        I0_ref = I0 if I0.dtype == torch.float64 else I0.float()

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
                ffn_mats,
                rope=rope_active,
                pos_ids=pos_ids,
                edge_bias=edge_bias,
                causal=causal,
            )
            step_norms.append(torch.linalg.vector_norm((h - h_prev).float(), dim=-1).mean())
            helicities.append(self._helicity_abs_mean(h, A_vec))
            if not causal:
                elsasser_errs.append((I_next.to(I0_ref.dtype) - I0_ref).abs().max())

            if traj is not None:
                traj.append(h)
            if all_logits_list is not None:
                all_logits_list.append(self._readout(h, A_vec))
            if aux_list is not None:
                aux_list.append(self.aux_head(self._readout_features(h, A_vec).mean(dim=1)))

        logits = (
            all_logits_list[-1]
            if (all_logits_list is not None and len(all_logits_list) > 0)
            else self._readout(h, A_vec)
        )
        metrics: Dict[str, Tensor] = {}
        if step_norms:
            metrics["step_norm"] = torch.stack(step_norms, dim=0)
            metrics["helicity_abs_mean"] = torch.stack(helicities, dim=0)
            if elsasser_errs:
                metrics["elsasser_err"] = torch.stack(elsasser_errs, dim=0)

        return LoopOutput(
            logits=logits,
            all_logits=torch.stack(all_logits_list, dim=0) if (all_logits_list is not None and len(all_logits_list) > 0) else None,
            trajectory=torch.stack(traj, dim=0) if traj is not None else None,
            aux_logits=torch.stack(aux_list, dim=0) if (aux_list is not None and len(aux_list) > 0) else None,
            aux_metrics=metrics,
        )


MINK_PRESETS: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("Mink1_Cl12",      "256K_wide_d"): dict(d_model=192, n_heads=6, h_ff=544,  r_ext=24),
    ("Mink1_Cl12",      "64K_wide_d"):  dict(d_model=96,  n_heads=4, h_ff=264,  r_ext=12),
    ("Mink1_Cl12",      "64K_same_d"):  dict(d_model=64,  n_heads=4, h_ff=1080, r_ext=8),
    ("Mink3_DiracWave", "256K_wide_d"): dict(d_model=192, n_heads=6, h_ff=544,  r_ext=24),
    ("Mink3_DiracWave", "64K_wide_d"):  dict(d_model=96,  n_heads=4, h_ff=264,  r_ext=12),
    ("Mink3_DiracWave", "64K_same_d"):  dict(d_model=64,  n_heads=4, h_ff=1080, r_ext=8),
    ("Ref_Cl30",        "256K_wide_d"): dict(d_model=192, n_heads=6, h_ff=544,  r_ext=24),
    ("Ref_Cl30",        "64K_wide_d"):  dict(d_model=96,  n_heads=4, h_ff=264,  r_ext=12),
    ("Ref_Cl30",        "64K_same_d"):  dict(d_model=64,  n_heads=4, h_ff=1080, r_ext=8),
    ("Mink2_SL2C",      "256K_wide_d"): dict(d_model=192, n_heads=6, h_ff=384,  r_ext=24),
    ("Mink2_SL2C",      "64K_wide_d"):  dict(d_model=96,  n_heads=4, h_ff=184,  r_ext=12),
    ("Mink2_SL2C",      "64K_same_d"):  dict(d_model=64,  n_heads=4, h_ff=960,  r_ext=8),
}


def build_minkowski_model(
    variant: str,
    preset: str,
    vocab_size: int,
    out_classes: int,
    **kwargs: Any,
) -> MinkowskiHybridModel:
    key = (variant, preset)
    if key not in MINK_PRESETS:
        raise ValueError(f"Unknown (variant, preset)={key!r}")
    cfg = dict(MINK_PRESETS[key])
    cfg.update(kwargs)
    return MinkowskiHybridModel(vocab_size=vocab_size, out_classes=out_classes, variant=variant, **cfg)


def inspect_mink_physics(model: nn.Module) -> Dict[str, Any]:
    blk = getattr(model.loop_block, "_orig_mod", model.loop_block)
    if not isinstance(blk, MinkowskiHybridBlock):
        return {}
    with torch.no_grad():
        d = blk.d_model
        dh2 = blk.d_half
        eta1 = (0.10 + 0.60 * torch.sigmoid(blk.eta_B1_raw.float())).mean().item()
        au1 = blk.au_min + (blk.au_max - blk.au_min) * torch.sigmoid(blk.a_u1.float())
        au_fast = au1[: blk.u_fast_dim].mean().item()
        au_slow = au1[blk.u_fast_dim :].mean().item()
        gH = (0.60 * torch.sigmoid(blk.gamma_H_raw.float())).mean().item()
        W_qk = blk.Wqkv.weight[: 2 * d].float()
        b_e = float(W_qk[:, :dh2].pow(2).sum().item())
        u_e = float(W_qk[:, dh2:].pow(2).sum().item())
        b_qk_frac = b_e / max(b_e + u_e, 1e-12)
        out: Dict[str, Any] = {
            "eta_B1_mean": round(eta1, 4),
            "au1_fast_mean": round(au_fast, 4),
            "au1_slow_mean": round(au_slow, 4),
            "gamma_H_mean": round(gH, 4),
            "b_qk_energy_frac": round(b_qk_frac, 4),
        }
        if blk.use_sl2c and blk.wL1_raw is not None:
            wL1 = (blk.boost_cap_ratio * torch.sigmoid(blk.wL1_raw.float())).mean().item()
            wL2 = (blk.boost_cap_ratio * torch.sigmoid(blk.wL2_raw.float())).mean().item()
            out["sl2c_wL1_mean"] = round(wL1, 4)
            out["sl2c_wL2_mean"] = round(wL2, 4)
        if blk.use_dirac_wave and blk.c_wave_raw is not None:
            cw = (blk.c_wave_max * torch.sigmoid(blk.c_wave_raw.float()))
            out["c_wave_mean"] = round(cw.mean().item(), 4)
            out["c_wave_max_learned"] = round(cw.max().item(), 4)
    return out
