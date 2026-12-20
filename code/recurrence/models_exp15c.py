#!/usr/bin/env python3
"""exp15c_arch_ablate: Exact 9-Model (+ optional cand_f_v1_nocl) Architecture Ablation Suite.

Models (all matched in P_core within ~1-2%):
  1. b1_rmsnorm                  - Standard Pre-RMSNorm + QK-Norm Looped Transformer (exp11 baseline)
  2. full_cand_f                 - Mink1_Cl12_fullrank_wext (Elsasser + Cayley SU(2) + Cl(1,2) + full-rank Wext, Zero-LN)
  3. dyt_zeroln                  - DyT (arXiv:2503.10622) replacing every RMSNorm in b1 (Zero-LN)
  4. derf_zeroln                 - Derf (arXiv:2512.10938) replacing every RMSNorm in b1 (Zero-LN)
  5. scornn_cayley_linear        - scoRNN-style (arXiv:1707.09520) pure Cayley orthogonal map (I-A)(I+A)^{-1} (Zero-LN)
  6. only_elsasser               - Elsasser ON, Cayley SU(2) OFF, Cl(1,2) OFF, full-rank Wext ON (Zero-LN)
  7. only_cayley_su2             - Cayley SU(2) ON, Elsasser OFF, Cl(1,2) OFF, full-rank Wext ON (Zero-LN)
  8. only_cl12_wext              - Cl(1,2) ON, Elsasser OFF, Cayley SU(2) OFF, full-rank Wext ON (Zero-LN)
  9. no_elsasser_cayley_plus_cl12- Cayley SU(2) + Cl(1,2) ON, Elsasser OFF, full-rank Wext ON (Zero-LN)
 Optional diagnostic:
 10. cand_f_v1_nocl              - Pure Paper v1 cand_f (Elsasser + Cayley SU(2) ON, Cl(1,2) OFF, full-rank Wext ON, Zero-LN)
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
EXP7_ROOT = Path(__file__).resolve().parent
EXP8_ROOT = Path(__file__).resolve().parent
for p in (EXP8_ROOT, EXP7_ROOT, EXP6_ROOT, LAB_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from plasma_models.baselines import B1_Looped
from plasma_models.plasma_elsasser import ElsasserPlasmaLoopModel, dirac_chirality_swap_u
from plasma_models.plasma_elsasser import quat_left_boris_double
from plasma_models.protocol import (
    EdgeBiasEncoder,
    InputEncoder,
    LoopModel,
    LoopOutput,
    RotaryEmbedding,
    build_attn_mask,
)
from minkowski_ops import MinkowskiHybridModel, ScaledCliffordLinear

MODELS_9 = [
    "b1_rmsnorm",
    "full_cand_f",
    "dyt_zeroln",
    "derf_zeroln",
    "scornn_cayley_linear",
    "only_elsasser",
    "only_cayley_su2",
    "only_cl12_wext",
    "no_elsasser_cayley_plus_cl12",
]

MODELS_10 = MODELS_9 + ["cand_f_v1_nocl"]


# ==============================================================================
# 1. Drop-in Zero-LN Normalizer Alternatives: DyT (2503.10622) & Derf (2512.10938)
# ==============================================================================

class DyT(nn.Module):
    """Dynamic Tanh (Zhu et al., CVPR 2025, arXiv:2503.10622): gamma * tanh(alpha * x) + beta."""

    def __init__(self, dim: int, alpha_init: float = 0.5) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1,), float(alpha_init)))
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.weight.to(x.dtype) * torch.tanh(self.alpha.to(x.dtype) * x) + self.bias.to(x.dtype)


class Derf(nn.Module):
    """Dynamic erf (arXiv:2512.10938, Dec 2025): gamma * erf(alpha * x + s) + beta."""

    def __init__(self, dim: int, alpha_init: float = 0.5, s_init: float = 0.0) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1,), float(alpha_init)))
        self.s = nn.Parameter(torch.full((1,), float(s_init)))
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.weight.to(x.dtype) * torch.erf(
            self.alpha.to(x.dtype) * x + self.s.to(x.dtype)
        ) + self.bias.to(x.dtype)


class PointwiseZeroLNB1Block(nn.Module):
    """Exact copy of B1 LoopedTransformerBlock with RMSNorm/QK-Norm replaced by DyT or Derf."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        norm_kind: str = "dyt",
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm_kind = norm_kind

        def _make(dim: int) -> nn.Module:
            if norm_kind == "dyt":
                return DyT(dim, alpha_init=0.5)
            if norm_kind == "derf":
                return Derf(dim, alpha_init=0.5, s_init=0.0)
            raise ValueError(f"Unknown norm_kind={norm_kind}")

        self.w_g = nn.Linear(d_model, d_model, bias=False)
        self.w_u = nn.Linear(d_model, d_model, bias=False)

        self.act1 = _make(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.q_act = _make(self.head_dim)
        self.k_act = _make(self.head_dim)

        self.act2 = _make(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def project_input(self, u: Tensor) -> Tensor:
        return self.w_u(u)

    def forward(
        self,
        h: Tensor,
        u_proj: Optional[Tensor],
        rope: Optional[RotaryEmbedding],
        *,
        pos_ids: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        is_causal: bool = False,
        causal: bool = False,
    ) -> Tensor:
        B, L, D = h.shape
        if u_proj is not None:
            h = h + torch.sigmoid(self.w_g(h)) * u_proj

        x = self.act1(h)
        q = self.w_q(x).view(B, L, self.n_heads, self.head_dim)
        k = self.w_k(x).view(B, L, self.n_heads, self.head_dim)
        v = self.w_v(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.q_act(q).transpose(1, 2)
        k = self.k_act(k).transpose(1, 2)
        if rope is not None:
            q, k = rope.apply(q, k, pos_ids=pos_ids)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        h = h + self.w_o(attn_out)

        x2 = self.act2(h)
        h = h + self.w_down(F.silu(self.w_gate(x2)) * self.w_up(x2))
        return h


class PointwiseZeroLNB1Model(LoopModel):
    """B1_Looped with every RMSNorm (norm1, norm2, q_norm, k_norm, final_norm) replaced by DyT or Derf."""

    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 768,
        norm_kind: str = "dyt",
        use_rope: bool = True,
        num_edge_types: int = 0,
        aux_classes: int = 0,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_obs = d_model
        self.use_rope = use_rope
        self.zero_ln = True
        self.head_norm = False
        self.norm_kind = norm_kind

        self.encoder = InputEncoder(vocab_size, d_model, input_mode="tokens")
        self.edge_emb = EdgeBiasEncoder(num_edge_types, n_heads) if num_edge_types > 0 else None
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max_seq_len)
        self.loop_block: nn.Module = PointwiseZeroLNB1Block(d_model, n_heads, d_ff, norm_kind=norm_kind)
        self.final_act: nn.Module = DyT(d_model, alpha_init=0.5) if norm_kind == "dyt" else Derf(d_model, alpha_init=0.5, s_init=0.0)
        self.head = nn.Linear(d_model, out_classes)
        self.aux_head = nn.Linear(d_model, aux_classes) if aux_classes > 0 else None
        self._init_weights()

    def _init_weights(self) -> None:
        blk = self.loop_block
        scale = 1.0 / math.sqrt(2.0)
        for lin in (blk.w_q, blk.w_k, blk.w_v, blk.w_gate, blk.w_up, blk.w_g, blk.w_u):
            nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(lin.in_features))
        for lin in (blk.w_o, blk.w_down):
            nn.init.normal_(lin.weight, mean=0.0, std=scale / math.sqrt(lin.in_features))

    def _readout(self, h: Tensor) -> Tensor:
        return self.head(self.final_act(h))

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
        raw_blk = getattr(self.loop_block, "_orig_mod", self.loop_block)
        x0 = self.encoder(tokens)
        h = x0
        _, L, _ = h.shape
        edge_bias = self.edge_emb(edge_attr) if (self.edge_emb is not None and edge_attr is not None) else None
        attn_mask, is_causal = build_attn_mask(L, causal, edge_bias, h.device, h.dtype)
        rope_active = self.rope if self.use_rope else None
        u_proj = raw_blk.project_input(x0) if step_inputs is None else None

        traj = [h] if return_trajectory else None
        all_logits = [] if return_all_logits else None
        for step in range(num_loops):
            u_cur = raw_blk.project_input(self.encoder(step_inputs[step])) if step_inputs is not None else u_proj
            h = self.loop_block(
                h, u_cur, rope_active,
                pos_ids=pos_ids, attn_mask=attn_mask, is_causal=is_causal, causal=causal,
            )
            if traj is not None:
                traj.append(h)
            if all_logits is not None:
                all_logits.append(self._readout(h))
        logits = all_logits[-1] if all_logits is not None else self._readout(h)
        return LoopOutput(
            logits=logits,
            all_logits=torch.stack(all_logits, dim=0) if all_logits is not None else None,
            trajectory=torch.stack(traj, dim=0) if traj is not None else None,
        )


# ==============================================================================
# 2. scoRNN-style Pure Cayley Orthogonal Linear Recurrence (arXiv:1707.09520)
# ==============================================================================

class CayleySkewOrth(nn.Module):
    """Exact skew-symmetric Cayley orthogonal matrix W = (I + A)^{-1} (I - A), A = -A^T.

    Zero redundant parameters: stores strictly the d*(d-1)/2 upper-triangular entries of A.
    """

    def __init__(self, dim: int, init_std: float = 0.02) -> None:
        super().__init__()
        self.dim = dim
        r, c = torch.triu_indices(dim, dim, offset=1)
        self.register_buffer("tri_r", r, persistent=False)
        self.register_buffer("tri_c", c, persistent=False)
        self.register_buffer("eye", torch.eye(dim, dtype=torch.float32), persistent=False)
        self.skew_vec = nn.Parameter(torch.randn(r.numel()) * (init_std / math.sqrt(float(dim))))

    def build_matrix(self, dtype: torch.dtype) -> Tensor:
        with torch.amp.autocast(device_type=self.skew_vec.device.type, enabled=False):
            A = torch.zeros((self.dim, self.dim), device=self.skew_vec.device, dtype=torch.float32)
            sv = self.skew_vec.float()
            A[self.tri_r, self.tri_c] = sv
            A[self.tri_c, self.tri_r] = -sv
            eye = self.eye.to(device=self.skew_vec.device, dtype=torch.float32)
            W = torch.linalg.solve(eye + A, eye - A)
        return W.to(dtype)


class ScoRNNLoopedBlock(nn.Module):
    """Zero-LN Looped Transformer with scoRNN Cayley orthogonal state transition W = (I+A)^{-1}(I-A).

    No RMSNorm/LN, no Elsasser cross-helicity, no Clifford/Minkowski FFN.
    Uses soft-tanh Q,K bounding (c_q=10) matching cand_f for fair attention logit hygiene.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, c_q: float = 10.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.c_q = float(c_q)

        self.w_g = nn.Linear(d_model, d_model, bias=False)
        self.w_u = nn.Linear(d_model, d_model, bias=False)

        self.orth_attn = CayleySkewOrth(d_model)
        self.orth_ffn = CayleySkewOrth(d_model)

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def project_input(self, u: Tensor) -> Tensor:
        return self.w_u(u)

    def precompute_orth(self, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        return self.orth_attn.build_matrix(dtype), self.orth_ffn.build_matrix(dtype)

    def forward(
        self,
        h: Tensor,
        u_proj: Optional[Tensor],
        rope: Optional[RotaryEmbedding],
        orth_mats: Optional[Tuple[Tensor, Tensor]] = None,
        *,
        pos_ids: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        is_causal: bool = False,
        causal: bool = False,
    ) -> Tensor:
        B, L, D = h.shape
        if orth_mats is None:
            W1, W2 = self.precompute_orth(h.dtype)
        else:
            W1, W2 = orth_mats[0].to(h.dtype), orth_mats[1].to(h.dtype)

        if u_proj is not None:
            h = h + torch.sigmoid(self.w_g(h)) * u_proj

        q0 = self.w_q(h)
        k0 = self.w_k(h)
        q = (self.c_q * torch.tanh(q0 / self.c_q)).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = (self.c_q * torch.tanh(k0 / self.c_q)).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(h).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = rope.apply(q, k, pos_ids=pos_ids)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        h = F.linear(h, W1) + self.w_o(attn_out)

        delta_ffn = self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        h = F.linear(h, W2) + delta_ffn
        return h


class ScoRNNLoopedModel(LoopModel):
    """Zero-LN scoRNN Cayley orthogonal looped Transformer baseline."""

    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 684,
        c_q: float = 10.0,
        use_rope: bool = True,
        num_edge_types: int = 0,
        aux_classes: int = 0,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_obs = d_model
        self.use_rope = use_rope
        self.zero_ln = True
        self.head_norm = False

        self.encoder = InputEncoder(vocab_size, d_model, input_mode="tokens")
        self.edge_emb = EdgeBiasEncoder(num_edge_types, n_heads) if num_edge_types > 0 else None
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max_seq_len)
        self.loop_block: nn.Module = ScoRNNLoopedBlock(d_model, n_heads, d_ff, c_q=c_q)
        self.head = nn.Linear(d_model, out_classes)
        self.aux_head = nn.Linear(d_model, aux_classes) if aux_classes > 0 else None
        self._init_weights()

    def _init_weights(self) -> None:
        blk = self.loop_block
        scale = 1.0 / math.sqrt(2.0)
        for lin in (blk.w_q, blk.w_k, blk.w_v, blk.w_gate, blk.w_up, blk.w_g, blk.w_u):
            nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(lin.in_features))
        for lin in (blk.w_o, blk.w_down):
            nn.init.normal_(lin.weight, mean=0.0, std=scale / math.sqrt(lin.in_features))

    def _encode_unit_rms(self, x: Tensor) -> Tensor:
        # Match B1_Looped / B1_NoLN token embedding scale (no sqrt(d) blowup into unnormalized SwiGLU)
        return self.encoder(x)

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
        raw_blk = getattr(self.loop_block, "_orig_mod", self.loop_block)
        x0 = self._encode_unit_rms(tokens)
        h = x0
        _, L, _ = h.shape
        edge_bias = self.edge_emb(edge_attr) if (self.edge_emb is not None and edge_attr is not None) else None
        attn_mask, is_causal = build_attn_mask(L, causal, edge_bias, h.device, h.dtype)
        rope_active = self.rope if self.use_rope else None
        u_proj = raw_blk.project_input(x0) if step_inputs is None else None
        orth_mats = raw_blk.precompute_orth(h.dtype)

        traj = [h] if return_trajectory else None
        all_logits = [] if return_all_logits else None
        for step in range(num_loops):
            u_cur = raw_blk.project_input(self._encode_unit_rms(step_inputs[step])) if step_inputs is not None else u_proj
            h = self.loop_block(
                h, u_cur, rope_active, orth_mats,
                pos_ids=pos_ids, attn_mask=attn_mask, is_causal=is_causal, causal=causal,
            )
            if traj is not None:
                traj.append(h)
            if all_logits is not None:
                all_logits.append(self.head(h))
        logits = all_logits[-1] if all_logits is not None else self.head(h)
        return LoopOutput(
            logits=logits,
            all_logits=torch.stack(all_logits, dim=0) if all_logits is not None else None,
            trajectory=torch.stack(traj, dim=0) if traj is not None else None,
        )


# ==============================================================================
# 3. Ablatable Mink1_Cl12 / cand_f Block (Exact 2x2x2 Factorial, Full-Rank Wext)
# ==============================================================================

class AblatableMinkowskiBlock(nn.Module):
    """Exact component-level ablation of Mink1_Cl12_fullrank_wext (and cand_f v1).

    Toggles:
      - use_elsasser:   Biot-Savart curl A + Elsasser-Helicity retraction + mu/w_alf cross-coupling + [h,A] FFN/readout
      - use_cayley_su2: Double-angle Cayley SU(2) spinor rotation + Dirac chirality swap + RF coils (t, s)
      - use_cl12:       ScaledCliffordLinear("cl12") FFN vs dense linear Ponderomotive SwiGLU FFN
    Always keeps full-rank linear Wext (no low-rank bottleneck) and Zero-LN.
    """

    def __init__(
        self,
        d_model: int = 320,
        n_heads: int = 10,
        h_ff: int = 1600,
        *,
        use_elsasser: bool = True,
        use_cayley_su2: bool = True,
        use_cl12: bool = True,
        c_q: float = 10.0,
        c_s: float = 8.0,
        geom_fp32: bool = True,
    ) -> None:
        super().__init__()
        if d_model % 32 != 0 or (d_model // 4) % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be div by 32 and d_model//4 div by n_heads={n_heads}")
        if use_cl12 and (h_ff % 8 != 0 or d_model % 8 != 0):
            raise ValueError(f"Cl(1,2) requires d_model%8==0 and h_ff%8==0, got d={d_model}, h_ff={h_ff}")

        self.use_elsasser = bool(use_elsasser)
        self.use_cayley_su2 = bool(use_cayley_su2)
        self.use_cl12 = bool(use_cl12)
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

        self.out_ebs = d_model + (3 * self.K + self.Mu if self.use_cayley_su2 else 0)
        self.d_in_ff = (d_model + self.d_half) if self.use_elsasser else d_model

        self.c_q = float(c_q)
        self.c_s = float(c_s)
        self.au_min = 0.002
        self.au_max = 0.60
        self.geom_fp32 = geom_fp32

        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.Wo_ebs = nn.Linear(d_model, self.out_ebs, bias=False)
        self.Wext_ebs = nn.Linear(d_model, self.out_ebs, bias=False)

        if self.use_cl12:
            self.c_in_ff = self.d_in_ff // 8
            self.c_ff = h_ff // 8
            self.c_out_E = d_model // 8
            self.W_gate = ScaledCliffordLinear(self.c_in_ff, self.c_ff, gain=1.0, signature="cl12")
            self.W_up = ScaledCliffordLinear(self.c_in_ff, self.c_ff, gain=1.0, signature="cl12")
            self.W2_E = ScaledCliffordLinear(self.c_ff, self.c_out_E, gain=0.85, signature="cl12")
            if self.use_cayley_su2:
                self.c_out_B = (3 * self.K) // 8
                self.c_out_s = (self.Mu + 7) // 8
                self.W2_B = ScaledCliffordLinear(self.c_ff, self.c_out_B, gain=0.50, signature="cl12")
                self.W2_s = ScaledCliffordLinear(self.c_ff, self.c_out_s, gain=0.50, signature="cl12")
            else:
                self.W2_B = None
                self.W2_s = None
            self.Wgu = None
            self.W2_ebs = None
        else:
            self.W_gate = None
            self.W_up = None
            self.W2_E = None
            self.W2_B = None
            self.W2_s = None
            self.Wgu = nn.Linear(self.d_in_ff, 2 * h_ff, bias=False)
            self.W2_ebs = nn.Linear(h_ff, self.out_ebs, bias=False)

        self.vlasov_conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, bias=False)
        self.vlasov_g = nn.Parameter(torch.full((1, 1, d_model), 0.25))

        # ETD1 damping & input coupling rates (kept across all ablations)
        e1_init = torch.logspace(math.log10(0.25), math.log10(0.45), self.d_half)
        e2_init = torch.logspace(math.log10(0.18), math.log10(0.32), self.d_half)
        self.eta_B1_raw = nn.Parameter(torch.log((e1_init - 0.10) / (0.70 - e1_init)))
        self.eta_B2_raw = nn.Parameter(torch.log((e2_init - 0.08) / (0.60 - e2_init)))
        self.b_B1_raw = nn.Parameter(torch.full((self.d_half,), math.log(0.65 / (1.5 - 0.65))))
        self.b_B2_raw = nn.Parameter(torch.full((self.d_half,), math.log(0.20 / (1.5 - 0.20))))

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

        if self.use_elsasser:
            self.gamma_H_raw = nn.Parameter(torch.full((self.K,), math.log(0.35 / (0.60 - 0.35))))
            self.mu_raw = nn.Parameter(torch.full((self.K,), math.atanh(0.25 / 0.45)))
            self.w_alf_raw = nn.Parameter(torch.randn(self.K) * 0.15)
        else:
            self.register_parameter("gamma_H_raw", None)
            self.register_parameter("mu_raw", None)
            self.register_parameter("w_alf_raw", None)

        if self.use_cayley_su2:
            wB_logit = math.log(0.6 / (3.0 - 0.6))
            ws_logit = math.log(0.6 / (3.0 - 0.6))
            self.wB1_raw = nn.Parameter(torch.full((self.K,), wB_logit))
            self.wB2_raw = nn.Parameter(torch.full((self.K,), wB_logit))
            self.wB_ext_raw = nn.Parameter(torch.full((self.K,), math.log(0.75 / (1.5 - 0.75))))
            self.ws1_raw = nn.Parameter(torch.full((self.Mu,), ws_logit))
            self.ws2_raw = nn.Parameter(torch.full((self.Mu,), ws_logit))
            self.ws_ext_raw = nn.Parameter(torch.full((self.Mu,), math.log(0.75 / (2.0 - 0.75))))
        else:
            for nm in ("wB1_raw", "wB2_raw", "wB_ext_raw", "ws1_raw", "ws2_raw", "ws_ext_raw"):
                self.register_parameter(nm, None)

        self._init_weights()

    def _init_weights(self) -> None:
        d = self.d_model
        with torch.no_grad():
            for i in range(3):
                nn.init.xavier_normal_(self.Wqkv.weight[i * d : (i + 1) * d], gain=1.0)
            nn.init.xavier_normal_(self.Wo_ebs.weight[:d], gain=1.0)
            if self.out_ebs > d:
                nn.init.xavier_normal_(self.Wo_ebs.weight[d:], gain=0.5)
            nn.init.orthogonal_(self.Wext_ebs.weight[:d])
            if self.out_ebs > d:
                nn.init.zeros_(self.Wext_ebs.weight[d:])
            if not self.use_cl12:
                assert self.Wgu is not None and self.W2_ebs is not None
                for i in range(2):
                    nn.init.xavier_normal_(self.Wgu.weight[i * self.h_ff : (i + 1) * self.h_ff], gain=1.0)
                nn.init.xavier_normal_(self.W2_ebs.weight[:d], gain=0.85)
                if self.out_ebs > d:
                    nn.init.xavier_normal_(self.W2_ebs.weight[d:], gain=0.5)
            nn.init.normal_(self.vlasov_conv.weight, std=0.08)

    def precompute_ffn_weights(self, dtype: torch.dtype) -> Optional[Tuple[Tensor, Tensor]]:
        if not self.use_cl12:
            return None
        M_gu = torch.cat((self.W_gate.weight_matrix(dtype), self.W_up.weight_matrix(dtype)), dim=0)
        parts = [self.W2_E.weight_matrix(dtype)]
        if self.use_cayley_su2:
            parts.append(self.W2_B.weight_matrix(dtype))
            parts.append(self.W2_s.weight_matrix(dtype)[: self.Mu])
        M_w2 = torch.cat(parts, dim=0)
        return M_gu, M_w2

    def project_coil(self, u: Tensor) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        Bsz, N, _ = u.shape
        d = self.d_model
        ext = self.Wext_ebs(u)
        if not self.use_cayley_su2:
            return ext.float() if (self.geom_fp32 and torch.is_autocast_enabled()) else ext, None, None
        if self.geom_fp32 and torch.is_autocast_enabled():
            with torch.amp.autocast(device_type=u.device.type, enabled=False):
                ext_f = ext.float()
                wB_ext = (1.5 * torch.sigmoid(self.wB_ext_raw.float())).view(1, 1, self.K, 1)
                ws_ext = (2.0 * torch.sigmoid(self.ws_ext_raw.float())).view(1, 1, self.Mu, 1)
                E_ext = ext_f[..., :d]
                t_ext = wB_ext * torch.tanh(ext_f[..., d : d + 3 * self.K]).reshape(Bsz, N, self.K, 3)
                s_ext = ws_ext * torch.tanh(ext_f[..., d + 3 * self.K :]).reshape(Bsz, N, self.Mu, 1)
            return E_ext, t_ext, s_ext
        dt = ext.dtype
        wB_ext = (1.5 * torch.sigmoid(self.wB_ext_raw.to(dt))).view(1, 1, self.K, 1)
        ws_ext = (2.0 * torch.sigmoid(self.ws_ext_raw.to(dt))).view(1, 1, self.Mu, 1)
        return (
            ext[..., :d],
            wB_ext * torch.tanh(ext[..., d : d + 3 * self.K]).reshape(Bsz, N, self.K, 3),
            ws_ext * torch.tanh(ext[..., d + 3 * self.K :]).reshape(Bsz, N, self.Mu, 1),
        )

    def precompute_I0(self, B0_flat: Tensor, causal: bool) -> Optional[Tensor]:
        if not self.use_elsasser:
            return None
        Bsz, N, _ = B0_flat.shape
        b2 = (B0_flat.reshape(Bsz, N, self.K, 2).pow(2)).sum(dim=-1)
        return (0.5 * b2.mean(dim=1)) if not causal else (0.5 * b2.mean(dim=-1))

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
        self, B_cand: Tensor, Omega: Tensor, gamma_H: Tensor, I_target: Tensor, causal: bool
    ) -> Tuple[Tensor, Tensor, Tensor]:
        eps = 1e-12 if B_cand.dtype == torch.float64 else 1e-6
        A_cand = self._apply_curl(B_cand, Omega)
        b2 = (B_cand * B_cand).sum(dim=-1)
        ba = (B_cand * A_cand).sum(dim=-1)
        gH = gamma_H.view(1, 1, self.K)
        if not causal:
            I_cur = 0.5 * (b2 + gH * ba).mean(dim=1)
            scale = torch.sqrt((I_target + eps) / (I_cur + eps))
            sv = scale.unsqueeze(1).unsqueeze(-1)
            B_ret = sv * B_cand
            A_ret = sv * A_cand
            I_after = 0.5 * ((B_ret * B_ret).sum(dim=-1) + gH * (B_ret * A_ret).sum(dim=-1)).mean(dim=1)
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
        return torch.cat((0.5 * (au_spin[:nf] + au_spin[nf:fe]), 0.5 * (au_spin[fe:sm] + au_spin[sm:])), dim=0).view(1, 1, self.Mu, 1)

    def _substep1_geom(
        self,
        h: Tensor,
        P: Tensor,
        ebs1: Tensor,
        v_adv: Optional[Tensor],
        E_ext: Optional[Tensor],
        t_ext: Optional[Tensor],
        s_ext: Optional[Tensor],
        I0: Optional[Tensor],
        causal: bool,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        Bsz, N, d = h.shape
        dt = h.dtype

        eta_B1 = 0.10 + 0.60 * torch.sigmoid(self.eta_B1_raw.to(dt))
        au1 = self.au_min + (self.au_max - self.au_min) * torch.sigmoid(self.a_u1.to(dt))

        E1_raw = ebs1[..., :d]
        if v_adv is not None:
            E1_raw = E1_raw + self.vlasov_g.to(dt) * v_adv
        F_B1 = E1_raw[..., : self.d_half]
        F_u1 = E1_raw[..., self.d_half :]

        if self.use_cayley_su2:
            rate1_K = torch.cat((eta_B1, au1), dim=0).view(self.K, 4).mean(dim=-1).view(1, 1, self.K, 1)
            au1_Mu = self._pair_rates_u(au1)
            wB1 = (3.0 * torch.sigmoid(self.wB1_raw.to(dt))).view(1, 1, self.K, 1)
            ws1 = (3.0 * torch.sigmoid(self.ws1_raw.to(dt))).view(1, 1, self.Mu, 1)
            t1 = 0.25 * rate1_K * wB1 * torch.tanh(ebs1[..., d : d + 3 * self.K]).reshape(Bsz, N, self.K, 3)
            s1 = 0.50 * au1_Mu * ws1 * torch.tanh(ebs1[..., d + 3 * self.K :]).reshape(Bsz, N, self.Mu, 1)
            if t_ext is not None:
                t1 = t1 + t_ext.to(dt)
            if s_ext is not None:
                s1 = s1 + s_ext.to(dt)
            h_rot = quat_left_boris_double(h.reshape(Bsz, N, self.K, 4), t1).reshape(Bsz, N, d)
            B_rot = h_rot[..., : self.d_half]
            u_sw1 = dirac_chirality_swap_u(
                h_rot[..., self.d_half :].reshape(Bsz, N, self.n_spin_u, 4), s1
            ).reshape(Bsz, N, self.d_half)
        else:
            B_rot = h[..., : self.d_half]
            u_sw1 = h[..., self.d_half :]

        if E_ext is not None:
            E_ext_d = E_ext.to(dt)
            b_B1 = (1.5 * torch.sigmoid(self.b_B1_raw.to(dt))).view(1, 1, self.d_half)
            b_u1 = (1.5 * torch.sigmoid(self.b_u1_raw.to(dt))).view(1, 1, self.d_half)
            fb1_in = F_B1 + b_B1 * E_ext_d[..., : self.d_half]
            fu1_in = F_u1 + b_u1 * E_ext_d[..., self.d_half :]
        else:
            fb1_in, fu1_in = F_B1, F_u1

        eta1_v = eta_B1.view(1, 1, self.d_half)
        au1_v = au1.view(1, 1, self.d_half)

        if self.use_elsasser:
            assert I0 is not None
            Omega = self._compute_omega(P.to(dt), causal=causal)
            gamma_H = 0.60 * torch.sigmoid(self.gamma_H_raw.to(dt))
            mu = (0.45 * torch.tanh(self.mu_raw.to(dt))).view(1, 1, self.K, 1)
            w_alf = (0.45 * torch.tanh(self.w_alf_raw.to(dt))).view(1, 1, self.K, 1)
            A1_pre = self._apply_curl(B_rot.reshape(Bsz, N, self.K, 2), Omega)
            B_tgt1 = self.c_s * torch.tanh(fb1_in / self.c_s) + (mu * A1_pre).reshape(Bsz, N, self.d_half)
            B_cand1 = (1.0 - eta1_v) * B_rot + eta1_v * B_tgt1
            B_mid_2d, A_mid_2d, _ = self._elsasser_retract(
                B_cand1.reshape(Bsz, N, self.K, 2), Omega, gamma_H, I0.to(dt), causal=causal
            )
            B_mid = B_mid_2d.reshape(Bsz, N, self.d_half)
            u_drive1 = self.c_s * torch.tanh(fu1_in / self.c_s) - (w_alf * A_mid_2d).reshape(Bsz, N, self.d_half)
            u_mid = (1.0 - au1_v) * u_sw1 + au1_v * u_drive1
            return torch.cat((B_mid, u_mid), dim=-1), A_mid_2d, Omega

        B_tgt1 = self.c_s * torch.tanh(fb1_in / self.c_s)
        B_mid = (1.0 - eta1_v) * B_rot + eta1_v * B_tgt1
        u_drive1 = self.c_s * torch.tanh(fu1_in / self.c_s)
        u_mid = (1.0 - au1_v) * u_sw1 + au1_v * u_drive1
        return torch.cat((B_mid, u_mid), dim=-1), None, None

    def _substep2_geom(
        self,
        h_mid: Tensor,
        ebs2: Tensor,
        Omega: Optional[Tensor],
        E_ext: Optional[Tensor],
        I0: Optional[Tensor],
        causal: bool,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        Bsz, N, d = h_mid.shape
        dt = h_mid.dtype

        eta_B2 = 0.08 + 0.52 * torch.sigmoid(self.eta_B2_raw.to(dt))
        au2 = self.au_min + (self.au_max - self.au_min) * torch.sigmoid(self.a_u2.to(dt))

        F_B2 = ebs2[..., : self.d_half]
        F_u2 = ebs2[..., self.d_half : d]

        if self.use_cayley_su2:
            rate2_K = torch.cat((eta_B2, au2), dim=0).view(self.K, 4).mean(dim=-1).view(1, 1, self.K, 1)
            au2_Mu = self._pair_rates_u(au2)
            wB2 = (3.0 * torch.sigmoid(self.wB2_raw.to(dt))).view(1, 1, self.K, 1)
            ws2 = (3.0 * torch.sigmoid(self.ws2_raw.to(dt))).view(1, 1, self.Mu, 1)
            t2 = 0.25 * rate2_K * wB2 * torch.tanh(ebs2[..., d : d + 3 * self.K]).reshape(Bsz, N, self.K, 3)
            s2 = 0.50 * au2_Mu * ws2 * torch.tanh(ebs2[..., d + 3 * self.K :]).reshape(Bsz, N, self.Mu, 1)
            h_rot2 = quat_left_boris_double(h_mid.reshape(Bsz, N, self.K, 4), t2).reshape(Bsz, N, d)
            B_rot2 = h_rot2[..., : self.d_half]
            u_sw2 = dirac_chirality_swap_u(
                h_rot2[..., self.d_half :].reshape(Bsz, N, self.n_spin_u, 4), s2
            ).reshape(Bsz, N, self.d_half)
        else:
            B_rot2 = h_mid[..., : self.d_half]
            u_sw2 = h_mid[..., self.d_half :]

        if E_ext is not None:
            E_ext_d = E_ext.to(dt)
            b_B2 = (1.5 * torch.sigmoid(self.b_B2_raw.to(dt))).view(1, 1, self.d_half)
            b_u2 = (1.5 * torch.sigmoid(self.b_u2_raw.to(dt))).view(1, 1, self.d_half)
            fb2_in = F_B2 + b_B2 * E_ext_d[..., : self.d_half]
            fu2_in = 0.5 * u_sw2 + F_u2 + b_u2 * E_ext_d[..., self.d_half :]
        else:
            fb2_in = F_B2
            fu2_in = 0.5 * u_sw2 + F_u2

        eta2_v = eta_B2.view(1, 1, self.d_half)
        au2_v = au2.view(1, 1, self.d_half)

        B_tgt2 = self.c_s * torch.tanh(fb2_in / self.c_s)
        B_cand2 = (1.0 - eta2_v) * B_rot2 + eta2_v * B_tgt2
        u_drive2 = self.c_s * torch.tanh(fu2_in / self.c_s)
        u_next = (1.0 - au2_v) * u_sw2 + au2_v * u_drive2

        if self.use_elsasser:
            assert Omega is not None and I0 is not None
            gamma_H = 0.60 * torch.sigmoid(self.gamma_H_raw.to(dt))
            B_next_2d, A_next_2d, I_next = self._elsasser_retract(
                B_cand2.reshape(Bsz, N, self.K, 2), Omega, gamma_H, I0.to(dt), causal=causal
            )
            return torch.cat((B_next_2d.reshape(Bsz, N, self.d_half), u_next), dim=-1), A_next_2d, I_next

        return torch.cat((B_cand2, u_next), dim=-1), None, None

    def forward(
        self,
        h: Tensor,
        ext_fields: Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor]],
        I0: Optional[Tensor],
        *,
        ffn_mats: Optional[Tuple[Tensor, Tensor]] = None,
        rope: Optional[RotaryEmbedding] = None,
        pos_ids: Optional[Tensor] = None,
        edge_bias: Optional[Tensor] = None,
        causal: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        E_ext, t_ext, s_ext = ext_fields
        Bsz, N, d = h.shape
        orig_dtype = h.dtype
        use_fp32_geom = self.geom_fp32 and (h.dtype != torch.float64) and (torch.is_autocast_enabled() or h.dtype != torch.float32)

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
                    h.float(), P.float(), ebs1.float(),
                    v_adv.float() if v_adv is not None else None,
                    E_ext.float() if E_ext is not None else None,
                    t_ext.float() if t_ext is not None else None,
                    s_ext.float() if s_ext is not None else None,
                    I0.float() if I0 is not None else None,
                    causal=causal,
                )
            h_mid = h_mid_f.to(orig_dtype)
            A_mid = A_mid_f.to(orig_dtype) if A_mid_f is not None else None
        else:
            h_mid, A_mid, Omega_f = self._substep1_geom(
                h, P, ebs1, v_adv, E_ext, t_ext, s_ext, I0, causal=causal
            )

        if self.use_elsasser:
            assert A_mid is not None
            glu_in = torch.cat((h_mid, A_mid.reshape(Bsz, N, self.d_half)), dim=-1)
        else:
            glu_in = h_mid

        if self.use_cl12:
            if ffn_mats is None:
                mat_dtype = torch.get_autocast_dtype(h.device.type) if torch.is_autocast_enabled() else glu_in.dtype
                M_gu, M_w2 = self.precompute_ffn_weights(mat_dtype)
            else:
                M_gu, M_w2 = ffn_mats
            gu = F.linear(glu_in, M_gu)
            g0, u0 = gu.chunk(2, dim=-1)
            m_hid = F.silu(2.0 * torch.tanh(g0 / 2.0)) * u0
            ebs2 = F.linear(m_hid, M_w2)
        else:
            assert self.Wgu is not None and self.W2_ebs is not None
            gu = self.Wgu(glu_in)
            g0, u0 = gu.chunk(2, dim=-1)
            m_hid = F.silu(2.0 * torch.tanh(g0 / 2.0)) * u0
            ebs2 = self.W2_ebs(m_hid)

        if use_fp32_geom:
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                h_next_f, A_next_f, I_next = self._substep2_geom(
                    h_mid.float(), ebs2.float(), Omega_f,
                    E_ext.float() if E_ext is not None else None,
                    I0.float() if I0 is not None else None,
                    causal=causal,
                )
            h_next = h_next_f.to(orig_dtype)
            A_next = A_next_f.to(orig_dtype) if A_next_f is not None else None
        else:
            h_next, A_next, I_next = self._substep2_geom(
                h_mid, ebs2, Omega_f, E_ext, I0, causal=causal
            )

        return h_next, A_next, I_next


class AblatableMinkowskiModel(LoopModel):
    """Zero-LN LoopModel wrapping AblatableMinkowskiBlock."""

    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        *,
        d_model: int = 320,
        n_heads: int = 10,
        h_ff: int = 1600,
        use_elsasser: bool = True,
        use_cayley_su2: bool = True,
        use_cl12: bool = True,
        c_q: float = 10.0,
        c_s: float = 8.0,
        geom_fp32: bool = True,
        use_rope: bool = True,
        num_edge_types: int = 0,
        aux_classes: int = 0,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_obs = d_model
        self.K = d_model // 4
        self.d_half = d_model // 2
        self.zero_ln = True
        self.head_norm = False
        self.use_elsasser = bool(use_elsasser)
        self.use_cayley_su2 = bool(use_cayley_su2)
        self.use_cl12 = bool(use_cl12)
        self.use_rope = use_rope

        self.encoder = InputEncoder(vocab_size, d_model, input_mode="tokens")
        self.edge_emb = EdgeBiasEncoder(num_edge_types, n_heads) if num_edge_types > 0 else None
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max_seq_len)
        self.loop_block: nn.Module = AblatableMinkowskiBlock(
            d_model=d_model, n_heads=n_heads, h_ff=h_ff,
            use_elsasser=use_elsasser, use_cayley_su2=use_cayley_su2, use_cl12=use_cl12,
            c_q=c_q, c_s=c_s, geom_fp32=geom_fp32,
        )
        readout_dim = (d_model + self.d_half) if self.use_elsasser else d_model
        self.head = nn.Linear(readout_dim, out_classes)
        self.aux_head = nn.Linear(readout_dim, aux_classes) if aux_classes > 0 else None

    @property
    def _raw_loop_block(self) -> AblatableMinkowskiBlock:
        return getattr(self.loop_block, "_orig_mod", self.loop_block)  # type: ignore[return-value]

    def _encode_unit_rms(self, x: Tensor) -> Tensor:
        h = self.encoder(x)
        if self.encoder.input_mode == "tokens" and not x.is_floating_point():
            h = h * math.sqrt(float(self.d_model))
        return h

    def _readout(self, h: Tensor, A_vec: Optional[Tensor]) -> Tensor:
        if not self.use_elsasser:
            return self.head(h)
        Bsz, N, _ = h.shape
        A_flat = torch.zeros((Bsz, N, self.d_half), device=h.device, dtype=h.dtype) if A_vec is None else A_vec.reshape(Bsz, N, self.d_half)
        return self.head(torch.cat((h, A_flat), dim=-1))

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
        rope_active = self.rope if self.use_rope else None

        if raw_blk.geom_fp32 and torch.is_autocast_enabled():
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                I0 = raw_blk.precompute_I0(x0[..., : self.d_half].float(), causal=causal)
        else:
            I0 = raw_blk.precompute_I0(x0[..., : self.d_half], causal=causal)

        static_ext = raw_blk.project_coil(x0) if step_inputs is None else None
        if raw_blk.use_cl12:
            mat_dtype = torch.get_autocast_dtype(h.device.type) if torch.is_autocast_enabled() else h.dtype
            ffn_mats = raw_blk.precompute_ffn_weights(mat_dtype)
        else:
            ffn_mats = None

        traj = [h] if return_trajectory else None
        all_logits = [] if return_all_logits else None
        A_vec: Optional[Tensor] = None
        for step in range(num_loops):
            ext_fields = raw_blk.project_coil(self._encode_unit_rms(step_inputs[step])) if step_inputs is not None else static_ext
            h, A_vec, _ = self.loop_block(
                h, ext_fields, I0,
                ffn_mats=ffn_mats, rope=rope_active, pos_ids=pos_ids, edge_bias=edge_bias, causal=causal,
            )
            if traj is not None:
                traj.append(h)
            if all_logits is not None:
                all_logits.append(self._readout(h, A_vec))

        logits = all_logits[-1] if all_logits is not None else self._readout(h, A_vec)
        return LoopOutput(
            logits=logits,
            all_logits=torch.stack(all_logits, dim=0) if all_logits is not None else None,
            trajectory=torch.stack(traj, dim=0) if traj is not None else None,
        )


# ==============================================================================
# 4. Canonical Parameter-Matched Factory (tiers: "1M", "512K", "300K")
# ==============================================================================

MODEL_SPECS: Dict[str, Dict[str, Tuple[Any, ...]]] = {
    # tier -> name -> (kind, kwargs)
    "1M": {
        "b1_rmsnorm":                   ("b1",      dict(d_model=256, n_heads=8,  d_ff=768)),
        "dyt_zeroln":                   ("dyt",     dict(d_model=256, n_heads=8,  d_ff=768)),
        "derf_zeroln":                  ("derf",    dict(d_model=256, n_heads=8,  d_ff=768)),
        "scornn_cayley_linear":         ("scornn",  dict(d_model=256, n_heads=8,  d_ff=684)),
        "full_cand_f":                  ("ablate",  dict(d_model=320, n_heads=10, h_ff=1600, use_elsasser=True,  use_cayley_su2=True,  use_cl12=True)),
        "only_elsasser":                ("ablate",  dict(d_model=320, n_heads=10, h_ff=368,  use_elsasser=True,  use_cayley_su2=False, use_cl12=False)),
        "only_cayley_su2":              ("ablate",  dict(d_model=320, n_heads=10, h_ff=248,  use_elsasser=False, use_cayley_su2=True,  use_cl12=False)),
        "only_cl12_wext":               ("ablate",  dict(d_model=384, n_heads=12, h_ff=1712, use_elsasser=False, use_cayley_su2=False, use_cl12=True)),
        "no_elsasser_cayley_plus_cl12": ("ablate",  dict(d_model=320, n_heads=10, h_ff=1984, use_elsasser=False, use_cayley_su2=True,  use_cl12=True)),
        "cand_f_v1_nocl":               ("ablate",  dict(d_model=256, n_heads=8,  h_ff=448,  use_elsasser=True,  use_cayley_su2=True,  use_cl12=False)),
    },
    "512K": {
        "b1_rmsnorm":                   ("b1",      dict(d_model=192, n_heads=6, d_ff=508)),
        "dyt_zeroln":                   ("dyt",     dict(d_model=192, n_heads=6, d_ff=508)),
        "derf_zeroln":                  ("derf",    dict(d_model=192, n_heads=6, d_ff=508)),
        "scornn_cayley_linear":         ("scornn",  dict(d_model=192, n_heads=6, d_ff=444)),
        "full_cand_f":                  ("ablate",  dict(d_model=224, n_heads=7, h_ff=1008, use_elsasser=True,  use_cayley_su2=True,  use_cl12=True)),
        "only_elsasser":                ("ablate",  dict(d_model=224, n_heads=7, h_ff=304,  use_elsasser=True,  use_cayley_su2=False, use_cl12=False)),
        "only_cayley_su2":              ("ablate",  dict(d_model=224, n_heads=7, h_ff=216,  use_elsasser=False, use_cayley_su2=True,  use_cl12=False)),
        "only_cl12_wext":               ("ablate",  dict(d_model=256, n_heads=8, h_ff=1688, use_elsasser=False, use_cayley_su2=False, use_cl12=True)),
        "no_elsasser_cayley_plus_cl12": ("ablate",  dict(d_model=224, n_heads=7, h_ff=1456, use_elsasser=False, use_cayley_su2=True,  use_cl12=True)),
        "cand_f_v1_nocl":               ("ablate",  dict(d_model=192, n_heads=6, h_ff=312,  use_elsasser=True,  use_cayley_su2=True,  use_cl12=False)),
    },
    "310K": {
        "b1_rmsnorm":                   ("b1",      dict(d_model=128, n_heads=4, d_ff=548)),
        "dyt_zeroln":                   ("dyt",     dict(d_model=128, n_heads=4, d_ff=548)),
        "derf_zeroln":                  ("derf",    dict(d_model=128, n_heads=4, d_ff=548)),
        "scornn_cayley_linear":         ("scornn",  dict(d_model=128, n_heads=4, d_ff=508)),
        "full_cand_f":                  ("ablate",  dict(d_model=192, n_heads=6, h_ff=544,  use_elsasser=True,  use_cayley_su2=True,  use_cl12=True)),
        "only_elsasser":                ("ablate",  dict(d_model=192, n_heads=6, h_ff=160,  use_elsasser=True,  use_cayley_su2=False, use_cl12=False)),
        "only_cayley_su2":              ("ablate",  dict(d_model=192, n_heads=6, h_ff=84,   use_elsasser=False, use_cayley_su2=True,  use_cl12=False)),
        "only_cl12_wext":               ("ablate",  dict(d_model=192, n_heads=6, h_ff=1600, use_elsasser=False, use_cayley_su2=False, use_cl12=True)),
        "no_elsasser_cayley_plus_cl12": ("ablate",  dict(d_model=192, n_heads=6, h_ff=776,  use_elsasser=False, use_cayley_su2=True,  use_cl12=True)),
        "cand_f_v1_nocl":               ("ablate",  dict(d_model=160, n_heads=5, h_ff=160,  use_elsasser=True,  use_cayley_su2=True,  use_cl12=False)),
    },
}


def build_model_exp15c(name: str, tier: str, task_kw: Dict[str, Any]) -> LoopModel:
    kind, cfg = MODEL_SPECS[tier][name]
    kw = dict(cfg)
    kw.update(task_kw)
    if kind == "b1":
        return B1_Looped(use_norm=True, **kw)
    if kind == "dyt":
        return PointwiseZeroLNB1Model(norm_kind="dyt", **kw)
    if kind == "derf":
        return PointwiseZeroLNB1Model(norm_kind="derf", **kw)
    if kind == "scornn":
        return ScoRNNLoopedModel(**kw)
    if kind == "ablate":
        return AblatableMinkowskiModel(**kw)
    raise ValueError(f"Unknown kind={kind}")
