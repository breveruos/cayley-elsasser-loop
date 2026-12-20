#!/usr/bin/env python3
"""exp16b_arch_truth: Fixed, 100% fair Zero-LN baselines (P0-3 & P0-4 fixes).

Fixes relative to exp15c_arch_ablate/models_exp15c.py:
  1. PointwiseZeroLNB1ModelFixed (dyt_zeroln_fixed / derf_zeroln_fixed + *_conv):
     - Exact B1_Looped._init_weights residual scaling: res_scale = 1/sqrt(init_loops) = 0.25
       on w_o, w_down, AND w_u (fixes the 2.83x-4.0x oversized init bug in exp15c).
     - Unit-RMS token embedding scaling (* sqrt(d_model)) matching AblatableMinkowskiModel._encode_unit_rms
       so step-1 activations entering DyT(alpha*x) / Derf(alpha*x+s) have std ~ 1.0 (not 0.0625).
     - Optional use_causal_conv=True (k=3 depthwise causal conv, std=0.08 init, gate=0.25),
       active ONLY when causal=True, matching B1_Conv and vlasov_conv 1-to-1 on S_5.
  2. b1_conv_rmsnorm:
     - Exact B1_Conv from models/baselines.py (Pre-RMSNorm + QK-Norm + k=3 causal conv).
  3. ScoRNNFaithfulModel (scornn_faithful / scornn_faithful_conv, arXiv:1707.09520):
     - Scaled Cayley orthogonal map W = (I + A)^{-1} (I - A) D, where A = -A^T and
       D = diag(+1 * (d - d//2), -1 * (d//2)) is a fixed balanced sign matrix.
     - Unit-RMS token embedding scaling + exact 0.25 residual init on w_o, w_down, w_u.
     - Bounded tanh pre-activations x = tanh(h) and bounded tanh-gated FFN
       delta_ffn = w_down(tanh(w_gate(x2)) * tanh(w_up(x2))) (zero unnormalized quadratic SwiGLU blowup).
     - Optional k=3 causal conv active ONLY when causal=True (for S_5 parity).
     - Note: run_exp16b.py places skew_vec in the regular matrix_decay AdamW group (not phys_no_decay).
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
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from plasma_models.baselines import B1_Conv
from plasma_models.protocol import (
    EdgeBiasEncoder,
    InputEncoder,
    LoopModel,
    LoopOutput,
    RotaryEmbedding,
    build_attn_mask,
)


# ==============================================================================
# 1. Fixed DyT (arXiv:2503.10622) & Derf (arXiv:2512.10938) Looped Transformers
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


class PointwiseZeroLNB1BlockFixed(nn.Module):
    """Exact copy of B1 LoopedTransformerBlock with RMSNorm/QK-Norm replaced by DyT or Derf."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        norm_kind: str = "dyt",
        use_causal_conv: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm_kind = norm_kind
        self.use_causal_conv = bool(use_causal_conv)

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

        # Exact B1_Conv / vlasov_conv k=3 depthwise causal conv (active ONLY when causal=True)
        if self.use_causal_conv:
            self.causal_conv: Optional[nn.Conv1d] = nn.Conv1d(
                d_model, d_model, kernel_size=3, groups=d_model, bias=False
            )
            self.causal_conv_g = nn.Parameter(torch.full((1, 1, d_model), 0.25))
        else:
            self.causal_conv = None
            self.register_parameter("causal_conv_g", None)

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
        delta_attn = self.w_o(attn_out)
        if causal and self.causal_conv is not None and self.causal_conv_g is not None:
            conv_out = self.causal_conv(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
            delta_attn = delta_attn + self.causal_conv_g.to(delta_attn.dtype) * conv_out
        h = h + delta_attn

        x2 = self.act2(h)
        h = h + self.w_down(F.silu(self.w_gate(x2)) * self.w_up(x2))
        return h


class PointwiseZeroLNB1ModelFixed(LoopModel):
    """Fixed DyT/Derf looped Transformer: exact B1_Looped res_scale=0.25 + unit-RMS embedding + optional causal conv."""

    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 768,
        norm_kind: str = "dyt",
        use_causal_conv: bool = False,
        use_rope: bool = True,
        init_loops: int = 16,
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
        self.init_loops = int(init_loops)
        self.use_causal_conv = bool(use_causal_conv)

        self.encoder = InputEncoder(vocab_size, d_model, input_mode="tokens")
        self.edge_emb = EdgeBiasEncoder(num_edge_types, n_heads) if num_edge_types > 0 else None
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max_seq_len)
        self.loop_block: nn.Module = PointwiseZeroLNB1BlockFixed(
            d_model, n_heads, d_ff, norm_kind=norm_kind, use_causal_conv=use_causal_conv
        )
        self.final_act: nn.Module = (
            DyT(d_model, alpha_init=0.5) if norm_kind == "dyt" else Derf(d_model, alpha_init=0.5, s_init=0.0)
        )
        self.head = nn.Linear(d_model, out_classes)
        self.aux_head = nn.Linear(d_model, aux_classes) if aux_classes > 0 else None
        self._init_weights()

    @property
    def _raw_loop_block(self) -> PointwiseZeroLNB1BlockFixed:
        return getattr(self.loop_block, "_orig_mod", self.loop_block)  # type: ignore[return-value]

    def _init_weights(self) -> None:
        blk = self._raw_loop_block
        res_scale = 1.0 / math.sqrt(float(self.init_loops))  # = 0.25 for init_loops=16
        for lin in (blk.w_q, blk.w_k, blk.w_v, blk.w_gate, blk.w_up, blk.w_g):
            nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(lin.in_features))
        # Match B1_Looped._init_weights EXACTLY: 0.25 scaling on w_u, w_o, w_down
        nn.init.normal_(blk.w_u.weight, mean=0.0, std=res_scale / math.sqrt(blk.w_u.in_features))
        for lin in (blk.w_o, blk.w_down):
            nn.init.normal_(lin.weight, mean=0.0, std=res_scale / math.sqrt(lin.in_features))
        if blk.causal_conv is not None:
            nn.init.normal_(blk.causal_conv.weight, mean=0.0, std=0.08)

    def _encode_unit_rms(self, x: Tensor) -> Tensor:
        # Match AblatableMinkowskiModel._encode_unit_rms: token embeddings have std ~ 1.0 (not 0.0625)
        h = self.encoder(x)
        if self.encoder.input_mode == "tokens" and not x.is_floating_point():
            h = h * math.sqrt(float(self.d_model))
        return h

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
        raw_blk = self._raw_loop_block
        x0 = self._encode_unit_rms(tokens)
        h = x0
        _, L, _ = h.shape
        edge_bias = self.edge_emb(edge_attr) if (self.edge_emb is not None and edge_attr is not None) else None
        attn_mask, is_causal = build_attn_mask(L, causal, edge_bias, h.device, h.dtype)
        rope_active = self.rope if self.use_rope else None
        u_proj = raw_blk.project_input(x0) if step_inputs is None else None

        traj: Optional[List[Tensor]] = [h] if return_trajectory else None
        all_logits: Optional[List[Tensor]] = [] if return_all_logits else None
        for step in range(num_loops):
            u_cur = raw_blk.project_input(self._encode_unit_rms(step_inputs[step])) if step_inputs is not None else u_proj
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
# 2. Faithful scoRNN Scaled Cayley Orthogonal Map (Helfrich et al., ICML 2018, arXiv:1707.09520)
# ==============================================================================

class CayleySkewOrthScaled(nn.Module):
    """Scaled Cayley orthogonal matrix W = (I + A)^{-1} (I - A) D, A = -A^T, D = diag(+/- 1).

    Fixes vs exp15c CayleySkewOrth:
      - Adds fixed balanced diagonal scaling matrix D = diag(+1 * (d - n_neg), -1 * n_neg)
        with n_neg = d // 2 per Helfrich et al. (ICML 2018) to avoid -I eigenvalue singularity.
      - Computed strictly in FP32 with autocast disabled.
    """

    def __init__(self, dim: int, init_std: float = 0.02, n_neg: Optional[int] = None) -> None:
        super().__init__()
        self.dim = dim
        self.n_neg = dim // 2 if n_neg is None else int(n_neg)
        assert 0 <= self.n_neg <= dim
        r, c = torch.triu_indices(dim, dim, offset=1)
        self.register_buffer("tri_r", r, persistent=False)
        self.register_buffer("tri_c", c, persistent=False)
        self.register_buffer("eye", torch.eye(dim, dtype=torch.float32), persistent=False)
        d_vec = torch.ones(dim, dtype=torch.float32)
        if self.n_neg > 0:
            d_vec[dim - self.n_neg :] = -1.0
        self.register_buffer("diag_sign", d_vec, persistent=False)
        self.skew_vec = nn.Parameter(torch.randn(r.numel()) * (init_std / math.sqrt(float(dim))))

    def build_matrix(self, dtype: torch.dtype) -> Tensor:
        with torch.amp.autocast(device_type=self.skew_vec.device.type, enabled=False):
            A = torch.zeros((self.dim, self.dim), device=self.skew_vec.device, dtype=torch.float32)
            sv = self.skew_vec.float()
            A[self.tri_r, self.tri_c] = sv
            A[self.tri_c, self.tri_r] = -sv
            eye = self.eye.to(device=self.skew_vec.device, dtype=torch.float32)
            W_so = torch.linalg.solve(eye + A, eye - A)
            W = W_so * self.diag_sign.to(device=self.skew_vec.device, dtype=torch.float32).unsqueeze(0)
        return W.to(dtype)


class ScoRNNFaithfulBlock(nn.Module):
    """Zero-LN Looped Transformer with faithful scoRNN scaled Cayley orthogonal recurrence + bounded tanh."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        c_q: float = 10.0,
        use_causal_conv: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.c_q = float(c_q)
        self.use_causal_conv = bool(use_causal_conv)

        self.w_g = nn.Linear(d_model, d_model, bias=False)
        self.w_u = nn.Linear(d_model, d_model, bias=False)

        self.orth_attn = CayleySkewOrthScaled(d_model)
        self.orth_ffn = CayleySkewOrthScaled(d_model)

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

        if self.use_causal_conv:
            self.causal_conv: Optional[nn.Conv1d] = nn.Conv1d(
                d_model, d_model, kernel_size=3, groups=d_model, bias=False
            )
            self.causal_conv_g = nn.Parameter(torch.full((1, 1, d_model), 0.25))
        else:
            self.causal_conv = None
            self.register_parameter("causal_conv_g", None)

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

        # Bounded tanh pre-activation eliminates unbounded/quadratic blowup while preserving orthogonal W1, W2 on h
        x = torch.tanh(h)
        q0 = self.w_q(x)
        k0 = self.w_k(x)
        q = (self.c_q * torch.tanh(q0 / self.c_q)).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = (self.c_q * torch.tanh(k0 / self.c_q)).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = rope.apply(q, k, pos_ids=pos_ids)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        delta_attn = self.w_o(attn_out)
        if causal and self.causal_conv is not None and self.causal_conv_g is not None:
            conv_out = self.causal_conv(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
            delta_attn = delta_attn + self.causal_conv_g.to(delta_attn.dtype) * conv_out
        h = F.linear(h, W1) + delta_attn

        # Bounded tanh-gated FFN residual (NO unnormalized quadratic SwiGLU!)
        x2 = torch.tanh(h)
        delta_ffn = self.w_down(torch.tanh(self.w_gate(x2)) * torch.tanh(self.w_up(x2)))
        h = F.linear(h, W2) + delta_ffn
        return h


class ScoRNNFaithfulModel(LoopModel):
    """Faithful Zero-LN scoRNN scaled Cayley orthogonal looped Transformer."""

    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 684,
        c_q: float = 10.0,
        use_causal_conv: bool = False,
        use_rope: bool = True,
        init_loops: int = 16,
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
        self.init_loops = int(init_loops)
        self.use_causal_conv = bool(use_causal_conv)

        self.encoder = InputEncoder(vocab_size, d_model, input_mode="tokens")
        self.edge_emb = EdgeBiasEncoder(num_edge_types, n_heads) if num_edge_types > 0 else None
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max_seq_len)
        self.loop_block: nn.Module = ScoRNNFaithfulBlock(
            d_model, n_heads, d_ff, c_q=c_q, use_causal_conv=use_causal_conv
        )
        self.head = nn.Linear(d_model, out_classes)
        self.aux_head = nn.Linear(d_model, aux_classes) if aux_classes > 0 else None
        self._init_weights()

    @property
    def _raw_loop_block(self) -> ScoRNNFaithfulBlock:
        return getattr(self.loop_block, "_orig_mod", self.loop_block)  # type: ignore[return-value]

    def _init_weights(self) -> None:
        blk = self._raw_loop_block
        res_scale = 1.0 / math.sqrt(float(self.init_loops))  # = 0.25 for init_loops=16
        for lin in (blk.w_q, blk.w_k, blk.w_v, blk.w_gate, blk.w_up, blk.w_g):
            nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(lin.in_features))
        nn.init.normal_(blk.w_u.weight, mean=0.0, std=res_scale / math.sqrt(blk.w_u.in_features))
        for lin in (blk.w_o, blk.w_down):
            nn.init.normal_(lin.weight, mean=0.0, std=res_scale / math.sqrt(lin.in_features))
        if blk.causal_conv is not None:
            nn.init.normal_(blk.causal_conv.weight, mean=0.0, std=0.08)

    def _encode_unit_rms(self, x: Tensor) -> Tensor:
        h = self.encoder(x)
        if self.encoder.input_mode == "tokens" and not x.is_floating_point():
            h = h * math.sqrt(float(self.d_model))
        return h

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
        _, L, _ = h.shape
        edge_bias = self.edge_emb(edge_attr) if (self.edge_emb is not None and edge_attr is not None) else None
        attn_mask, is_causal = build_attn_mask(L, causal, edge_bias, h.device, h.dtype)
        rope_active = self.rope if self.use_rope else None
        u_proj = raw_blk.project_input(x0) if step_inputs is None else None
        orth_mats = raw_blk.precompute_orth(h.dtype)

        traj: Optional[List[Tensor]] = [h] if return_trajectory else None
        all_logits: Optional[List[Tensor]] = [] if return_all_logits else None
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
# 3. Canonical 1M Factory for exp16b_arch_truth
# ==============================================================================

MODEL_SPECS_16B: Dict[str, Tuple[str, Dict[str, Any]]] = {
    "dyt_zeroln_fixed":       ("dyt",    dict(d_model=256, n_heads=8, d_ff=768, use_causal_conv=False, init_loops=16)),
    "derf_zeroln_fixed":      ("derf",   dict(d_model=256, n_heads=8, d_ff=768, use_causal_conv=False, init_loops=16)),
    "scornn_faithful":        ("scornn", dict(d_model=256, n_heads=8, d_ff=684, use_causal_conv=False, init_loops=16)),
    "b1_conv_rmsnorm":        ("b1conv", dict(d_model=256, n_heads=8, d_ff=768, init_loops=16)),
    "dyt_zeroln_fixed_conv":  ("dyt",    dict(d_model=256, n_heads=8, d_ff=768, use_causal_conv=True,  init_loops=16)),
    "derf_zeroln_fixed_conv": ("derf",   dict(d_model=256, n_heads=8, d_ff=768, use_causal_conv=True,  init_loops=16)),
    "scornn_faithful_conv":   ("scornn", dict(d_model=256, n_heads=8, d_ff=684, use_causal_conv=True,  init_loops=16)),
}


def build_model_exp16b(name: str, task_kw: Dict[str, Any]) -> LoopModel:
    kind, cfg = MODEL_SPECS_16B[name]
    kw = dict(cfg)
    kw.update(task_kw)
    if kind == "b1conv":
        return B1_Conv(**kw)
    if kind == "dyt":
        return PointwiseZeroLNB1ModelFixed(norm_kind="dyt", **kw)
    if kind == "derf":
        return PointwiseZeroLNB1ModelFixed(norm_kind="derf", **kw)
    if kind == "scornn":
        return ScoRNNFaithfulModel(**kw)
    raise ValueError(f"Unknown kind={kind}")
