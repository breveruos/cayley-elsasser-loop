"""Standardized Transformer baselines: B0a (Unrolled), B0b (Deep Unrolled), B1 (Modern Looped), B1-NoLN."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .protocol import (
    EdgeBiasEncoder,
    InputEncoder,
    LoopModel,
    LoopOutput,
    RMSNorm,
    RotaryEmbedding,
    build_attn_mask,
)


class StandardTransformerLayer(nn.Module):
    """Pre-RMSNorm + RoPE + SwiGLU Transformer layer used in B0a / B0b."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = RMSNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(
        self,
        h: Tensor,
        rope: RotaryEmbedding,
        *,
        pos_ids: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        is_causal: bool = False,
    ) -> Tensor:
        B, L, D = h.shape
        x = self.norm1(h)
        q = self.w_q(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = rope.apply(q, k, pos_ids=pos_ids)
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        h = h + self.w_o(attn_out)

        x2 = self.norm2(h)
        ffn_out = self.w_down(F.silu(self.w_gate(x2)) * self.w_up(x2))
        h = h + ffn_out
        return h


class B0a_Unrolled(LoopModel):
    """Parameter-matched fixed-depth unrolled Transformer baseline.

    Default (B0a): 6 layers, d=128, H=4 (dh=32), d_ff=256 -> P_core = 984,704 exact.
    Also serves as B0b with num_layers=16, d_model=256, n_heads=8, d_ff=768 -> P_core = 13,639,936.
    """

    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        *,
        num_layers: int = 6,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 256,
        input_mode: str = "tokens",
        in_features: Optional[int] = None,
        num_edge_types: int = 16,
        aux_classes: int = 0,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_obs = d_model
        self.num_layers = num_layers
        self.zero_ln = False
        self.head_norm = True

        self.encoder = InputEncoder(vocab_size, d_model, input_mode=input_mode, in_features=in_features)
        self.edge_emb = EdgeBiasEncoder(num_edge_types, n_heads) if num_edge_types > 0 else None
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max_seq_len)

        self.layers = nn.ModuleList(
            [StandardTransformerLayer(d_model, n_heads, d_ff) for _ in range(num_layers)]
        )
        self.loop_block = self.layers  # Exposed for automated Zero-LN audit
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_classes)
        self.aux_head = nn.Linear(d_model, aux_classes) if aux_classes > 0 else None

        self._init_weights()

    def _init_weights(self) -> None:
        scale = 1.0 / math.sqrt(2.0 * self.num_layers)
        for layer in self.layers:
            for lin in (layer.w_q, layer.w_k, layer.w_v, layer.w_gate, layer.w_up):
                nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(lin.in_features))
            for lin in (layer.w_o, layer.w_down):
                nn.init.normal_(lin.weight, mean=0.0, std=scale / math.sqrt(lin.in_features))

    def _readout(self, h: Tensor) -> Tensor:
        return self.head(self.final_norm(h))

    def forward(
        self,
        tokens: Tensor,
        num_loops: int = 6,
        *,
        pos_ids: Optional[Tensor] = None,
        causal: bool = False,
        edge_attr: Optional[Tensor] = None,
        step_inputs: Optional[Tensor] = None,
        return_all_logits: bool = False,
        return_trajectory: bool = False,
    ) -> LoopOutput:
        h = self.encoder(tokens)
        B, L, _ = h.shape
        edge_bias = self.edge_emb(edge_attr) if (self.edge_emb is not None and edge_attr is not None) else None
        attn_mask, is_causal = build_attn_mask(L, causal, edge_bias, h.device, h.dtype)

        traj: Optional[List[Tensor]] = [h] if return_trajectory else None
        all_logits_list: Optional[List[Tensor]] = [] if return_all_logits else None
        aux_list: Optional[List[Tensor]] = [] if self.aux_head is not None else None
        step_norms: List[Tensor] = []

        for idx, layer in enumerate(self.layers):
            h_prev = h
            if step_inputs is not None and idx < step_inputs.shape[0]:
                h = h + self.encoder(step_inputs[idx])
            h = layer(h, self.rope, pos_ids=pos_ids, attn_mask=attn_mask, is_causal=is_causal)
            step_norms.append(
                torch.linalg.vector_norm((h - h_prev).float(), dim=-1).mean()
            )
            if traj is not None:
                traj.append(h)
            if all_logits_list is not None:
                all_logits_list.append(self._readout(h))
            if aux_list is not None:
                aux_list.append(self.aux_head(self.final_norm(h).mean(dim=1)))

        logits = all_logits_list[-1] if all_logits_list is not None else self._readout(h)
        return LoopOutput(
            logits=logits,
            all_logits=torch.stack(all_logits_list, dim=0) if all_logits_list is not None else None,
            trajectory=torch.stack(traj, dim=0) if traj is not None else None,
            aux_logits=torch.stack(aux_list, dim=0) if aux_list is not None else None,
            aux_metrics={"step_norm": torch.stack(step_norms, dim=0)},
        )

    def forward_from_state(
        self,
        z0: Tensor,
        num_loops: int = 6,
        *,
        x0: Optional[Tensor] = None,
        injection: bool = True,
        pos_ids: Optional[Tensor] = None,
        causal: bool = False,
        edge_attr: Optional[Tensor] = None,
    ) -> LoopOutput:
        h = z0
        _, L, _ = h.shape
        edge_bias = self.edge_emb(edge_attr) if (self.edge_emb is not None and edge_attr is not None) else None
        attn_mask, is_causal = build_attn_mask(L, causal, edge_bias, h.device, h.dtype)
        traj = [h]
        for layer in self.layers:
            h = layer(h, self.rope, pos_ids=pos_ids, attn_mask=attn_mask, is_causal=is_causal)
            traj.append(h)
        return LoopOutput(logits=self._readout(h), trajectory=torch.stack(traj, dim=0))


class LoopedTransformerBlock(nn.Module):
    """Weight-tied Pre-RMSNorm + QK-Norm + RoPE + SwiGLU + gated input injection block."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 768,
        *,
        use_norm: bool = True,
        use_fprm_scale: bool = False,
        use_causal_conv: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_norm = use_norm
        self.use_fprm_scale = use_fprm_scale
        self.use_causal_conv = use_causal_conv

        # Gated input injection: h_in = h + sigmoid(W_g h) * (W_u u)
        self.w_g = nn.Linear(d_model, d_model, bias=False)
        self.w_u = nn.Linear(d_model, d_model, bias=False)

        # Attention + QK-Norm
        self.norm1: nn.Module = RMSNorm(d_model) if use_norm else nn.Identity()
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.q_norm: nn.Module = RMSNorm(self.head_dim) if use_norm else nn.Identity()
        self.k_norm: nn.Module = RMSNorm(self.head_dim) if use_norm else nn.Identity()

        # SwiGLU FFN
        self.norm2: nn.Module = RMSNorm(d_model) if use_norm else nn.Identity()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

        if use_fprm_scale:
            self.res_scale_attn = nn.Parameter(torch.ones(1))
            self.res_scale_ffn = nn.Parameter(torch.ones(1))
        else:
            self.register_parameter("res_scale_attn", None)
            self.register_parameter("res_scale_ffn", None)

        # Optional 1,024-param strictly causal k=3 depthwise conv (active ONLY when causal=True)
        if use_causal_conv:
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

        x = self.norm1(h)
        q = self.w_q(x).view(B, L, self.n_heads, self.head_dim)
        k = self.w_k(x).view(B, L, self.n_heads, self.head_dim)
        v = self.w_v(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        if rope is not None:
            q, k = rope.apply(q, k, pos_ids=pos_ids)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        delta_attn = self.w_o(attn_out)
        if causal and self.causal_conv is not None and self.causal_conv_g is not None:
            conv_out = self.causal_conv(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
            delta_attn = delta_attn + self.causal_conv_g.to(delta_attn.dtype) * conv_out
        if self.res_scale_attn is not None:
            delta_attn = self.res_scale_attn * delta_attn
        h = h + delta_attn

        x2 = self.norm2(h)
        delta_ffn = self.w_down(F.silu(self.w_gate(x2)) * self.w_up(x2))
        if self.res_scale_ffn is not None:
            delta_ffn = self.res_scale_ffn * delta_ffn
        h = h + delta_ffn
        return h


class B1_Looped(LoopModel):
    """Strong modern looped Transformer baseline (Pre-RMSNorm + QK-Norm + RoPE + SwiGLU + gated injection).

    Default: d=256, H=8 (dh=32), d_ff=768 -> P_core = 983,872 exact (983,874 with use_fprm_scale=True).
    """

    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 768,
        use_norm: bool = True,
        use_fprm_scale: bool = False,
        use_causal_conv: bool = False,
        use_rope: bool = True,
        compile_block: bool = False,
        init_loops: int = 16,
        input_mode: str = "tokens",
        in_features: Optional[int] = None,
        num_edge_types: int = 16,
        aux_classes: int = 0,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_obs = d_model
        self.use_norm = use_norm
        self.use_rope = use_rope
        self.zero_ln = not use_norm
        self.head_norm = use_norm
        self.init_loops = init_loops

        self.encoder = InputEncoder(vocab_size, d_model, input_mode=input_mode, in_features=in_features)
        self.edge_emb = EdgeBiasEncoder(num_edge_types, n_heads) if num_edge_types > 0 else None
        self.rope = RotaryEmbedding(d_model // n_heads, max_seq_len=max_seq_len)

        self.loop_block: nn.Module = LoopedTransformerBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            use_norm=use_norm,
            use_fprm_scale=use_fprm_scale,
            use_causal_conv=use_causal_conv,
        )
        self.final_norm: nn.Module = RMSNorm(d_model) if use_norm else nn.Identity()
        self.head = nn.Linear(d_model, out_classes)
        self.aux_head = nn.Linear(d_model, aux_classes) if aux_classes > 0 else None

        self._init_weights()
        if compile_block:
            self.enable_block_compile(dynamic=True)

    @property
    def _raw_loop_block(self) -> LoopedTransformerBlock:
        return getattr(self.loop_block, "_orig_mod", self.loop_block)  # type: ignore[return-value]

    def _init_weights(self) -> None:
        blk = self._raw_loop_block
        res_scale = 1.0 / math.sqrt(float(self.init_loops))
        for lin in (blk.w_q, blk.w_k, blk.w_v, blk.w_gate, blk.w_up, blk.w_g):
            nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(lin.in_features))
        nn.init.normal_(blk.w_u.weight, mean=0.0, std=res_scale / math.sqrt(blk.w_u.in_features))
        # Scale residual projections by 1/sqrt(T) for clean deep-loop initialization
        for lin in (blk.w_o, blk.w_down):
            nn.init.normal_(lin.weight, mean=0.0, std=res_scale / math.sqrt(lin.in_features))
        if blk.causal_conv is not None:
            nn.init.normal_(blk.causal_conv.weight, mean=0.0, std=0.08)

    def _readout(self, h: Tensor) -> Tensor:
        return self.head(self.final_norm(h))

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
        x0 = self.encoder(tokens)
        h = x0
        Bsz, L, _ = h.shape
        edge_bias = self.edge_emb(edge_attr) if (self.edge_emb is not None and edge_attr is not None) else None
        attn_mask, is_causal = build_attn_mask(L, causal, edge_bias, h.device, h.dtype)
        rope_active = self.rope if self.use_rope else None

        static_u_proj = raw_blk.project_input(x0) if step_inputs is None else None
        traj: Optional[List[Tensor]] = [h] if return_trajectory else None
        all_logits_list: Optional[List[Tensor]] = [] if return_all_logits else None
        aux_list: Optional[List[Tensor]] = [] if self.aux_head is not None else None
        step_norms: List[Tensor] = []

        use_halt = (halt_tol is not None) and (not self.training) and (num_loops > 0)
        halted: Optional[Tensor] = torch.zeros((Bsz,), device=h.device, dtype=torch.bool) if use_halt else None
        halt_steps: Optional[Tensor] = torch.full((Bsz,), num_loops, device=h.device, dtype=torch.long) if use_halt else None
        frozen_h: Optional[Tensor] = None

        for step in range(num_loops):
            h_prev = h
            if step_inputs is not None:
                u_proj = raw_blk.project_input(self.encoder(step_inputs[step]))
            else:
                u_proj = static_u_proj
            h = self.loop_block(
                h,
                u_proj,
                rope_active,
                pos_ids=pos_ids,
                attn_mask=attn_mask,
                is_causal=is_causal,
                causal=causal,
            )
            step_norms.append(torch.linalg.vector_norm((h - h_prev).float(), dim=-1).mean())

            h_out = h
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
                        else:
                            frozen_h = torch.where(newly_halted.view(Bsz, 1, 1), h, frozen_h)
                        halt_steps = torch.where(newly_halted, torch.full_like(halt_steps, step_idx), halt_steps)
                        halted = halted | newly_halted
                if frozen_h is not None:
                    h_out = torch.where(halted.view(Bsz, 1, 1), frozen_h, h)

            if traj is not None:
                traj.append(h_out)
            if all_logits_list is not None:
                all_logits_list.append(self._readout(h_out))
            if aux_list is not None:
                aux_list.append(self.aux_head(self.final_norm(h_out).mean(dim=1)))

            if use_halt and halted is not None and halted.all():
                break

        h_final = torch.where(halted.view(Bsz, 1, 1), frozen_h, h) if (use_halt and halted is not None and frozen_h is not None) else h
        logits = (
            all_logits_list[-1]
            if (all_logits_list is not None and len(all_logits_list) > 0)
            else self._readout(h_final)
        )
        metrics: Dict[str, Tensor] = {}
        if step_norms:
            metrics["step_norm"] = torch.stack(step_norms, dim=0)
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
        _, L, _ = h.shape
        edge_bias = self.edge_emb(edge_attr) if (self.edge_emb is not None and edge_attr is not None) else None
        attn_mask, is_causal = build_attn_mask(L, causal, edge_bias, h.device, h.dtype)
        rope_active = self.rope if self.use_rope else None
        u_proj = raw_blk.project_input(x0 if x0 is not None else z0) if injection else None

        traj = [h]
        for _ in range(num_loops):
            h = self.loop_block(
                h,
                u_proj,
                rope_active,
                pos_ids=pos_ids,
                attn_mask=attn_mask,
                is_causal=is_causal,
                causal=causal,
            )
            traj.append(h)
        return LoopOutput(logits=self._readout(h), trajectory=torch.stack(traj, dim=0))


class B1_NoLN(B1_Looped):
    """Direct Zero-LN ablation of B1_Looped: all in-loop RMSNorm/QK-Norm replaced by nn.Identity().

    Default: d=256, H=8, d_ff=768 -> P_core = 983,040 exact.
    """

    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 768,
        use_fprm_scale: bool = False,
        use_rope: bool = True,
        compile_block: bool = False,
        init_loops: int = 16,
        input_mode: str = "tokens",
        in_features: Optional[int] = None,
        num_edge_types: int = 16,
        aux_classes: int = 0,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            out_classes=out_classes,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            use_norm=False,
            use_fprm_scale=use_fprm_scale,
            use_rope=use_rope,
            compile_block=compile_block,
            init_loops=init_loops,
            input_mode=input_mode,
            in_features=in_features,
            num_edge_types=num_edge_types,
            aux_classes=aux_classes,
            max_seq_len=max_seq_len,
        )


class B1_Conv(B1_Looped):
    """Fair causal-conv baseline: exact copy of B1_Looped + 1,024-param causal k=3 depthwise conv.

    Causal conv is active ONLY when causal=True, matching cand_e's Vlasov advection 1-to-1.
    Default: d=256, H=8, d_ff=768 -> P_core = 984,896 exact (+0.10% vs B1).
    """

    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 768,
        use_fprm_scale: bool = False,
        use_rope: bool = True,
        compile_block: bool = False,
        init_loops: int = 16,
        input_mode: str = "tokens",
        in_features: Optional[int] = None,
        num_edge_types: int = 16,
        aux_classes: int = 0,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            out_classes=out_classes,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            use_norm=True,
            use_fprm_scale=use_fprm_scale,
            use_causal_conv=True,
            use_rope=use_rope,
            compile_block=compile_block,
            init_loops=init_loops,
            input_mode=input_mode,
            in_features=in_features,
            num_edge_types=num_edge_types,
            aux_classes=aux_classes,
            max_seq_len=max_seq_len,
        )
