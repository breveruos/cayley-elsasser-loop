#!/usr/bin/env python3
"""Unified RTX 3090 Training, Evaluation, and Tier A3 Taylor Attractor CLI.

Implements the standardized Phase 1 benchmark protocol (benchmark_spec.md):
  - Imports build_model from models (conforming to LoopModelProtocol), plus --mock-model for
    self-contained smoke verification.
  - 2026 SOTA training recipe:
      * AdamW(betas=(0.9, 0.95), eps=1e-8, wd=0.01) with zero WD on 1D/embed/bias/norm/phase params
      * 5% linear warmup -> cosine decay to 0.05 * lr_max
      * Global L2 grad clip 1.0 + pre-clip grad norm logging every 50 steps
      * Optional EMA (--ema 0.999) and optional Stablemax CE (--loss ce|stablemax)
      * BF16 autocast + FP32 master weights & FP32 loss
      * Randomized T ~ Uniform[T_min, T_max] + last-4-step deep supervision [0.1, 0.2, 0.3, 0.4]
      * Task-specific auxiliary losses (A2 distractor parity, B2a clue preservation, B3 co-fusion)
  - Exact Tier A3 Taylor Attractor Evaluator (--eval-a3) in strict FP32 checking all 5 gates:
      1. Contraction: Delta_h(64) < 0.05 and Delta_h(128) < Delta_h(16)
      2. Non-collapse: erank_c(128)/erank_c(16) >= 0.50, cos_sim(128) < 0.75, dirichlet(128) > 0.20
      3. Basin of attraction (20% perturb at t=32 -> t=64): eta_return < 0.50, pred_recovery >= 0.90,
         inter-input separation S_inter(64) >= 0.25
      4. 8x depth stability: SRR_128 >= 0.98
      5. Useful extra depth: Delta_OOD(64 - 16) > +0.05
  - Saves standardized metrics.json + checkpoints under <results_dir>/<run_name>/.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import inspect
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tasks import TaskBundle, build_task, list_tasks
from tasks import sudoku_task
echo_strict_task = echo_task = gpu_fusion_task = lattice_iter_task = math_suite = None


# ---------------------------------------------------------------------------
# Reproducibility & Precision Utilities
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Losses: Standard CE & Stablemax CE (FP32, Masked-Logit Safe)
# ---------------------------------------------------------------------------

def stablemax_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    reduction: str = "mean",
    eps: float = 1e-12,
) -> torch.Tensor:
    """Stablemax cross-entropy in strict FP32 (Prieto et al., 2025).

    s(x) = x + 1 for x >= 0, 1 / (1 - x) for x < 0, and 0 for masked logits (<= -1e8).
    """
    z = logits.float()
    masked = z <= -1e8
    z_safe = z.masked_fill(masked, 0.0)
    s = torch.where(z_safe >= 0.0, z_safe + 1.0, 1.0 / (1.0 - z_safe))
    s = s.masked_fill(masked, 0.0)
    denom = s.sum(dim=-1, keepdim=True).clamp_min(eps)
    probs = s / denom
    target_probs = probs.gather(dim=-1, index=targets.long().unsqueeze(-1)).squeeze(-1)
    nll = -torch.log(target_probs.clamp_min(eps))
    if reduction == "none":
        return nll
    if reduction == "sum":
        return nll.sum()
    return nll.mean()


def make_ce_loss_fn(loss_type: str) -> Callable[..., torch.Tensor]:
    if loss_type == "ce":
        def _ce(logits: torch.Tensor, targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
            return F.cross_entropy(logits.float(), targets.long(), reduction=reduction)
        return _ce
    if loss_type == "stablemax":
        def _sm(logits: torch.Tensor, targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
            return stablemax_cross_entropy(logits, targets, reduction=reduction)
        return _sm
    raise ValueError(f"Unknown --loss {loss_type!r}; expected 'ce' or 'stablemax'.")


# ---------------------------------------------------------------------------
# Optimizer Parameter Grouping & Warmup-Cosine Schedule & Optional EMA
# ---------------------------------------------------------------------------

PHYS_PARAM_KEYWORDS = (
    "task_bias",
    "task_coil",
    "eta_b",
    "a_u",
    "b_b",
    "b_u",
    "gamma_h",
    "mu_raw",
    "w_alf",
    "wb1",
    "wb2",
    "wbext",
    "ws1",
    "ws2",
    "wsext",
    "vlasov_g",
    "causal_conv_g",
    "res_scale",
    "phase",
    "theta",
    "omega",
    "angle",
    "freq",
    "alpha",
    "gamma",
    "beta",
    "dt",
    "step_size",
)

EMBED_NO_WD_KEYWORDS = (
    "emb",
    "embed",
)

ZERO_WD_KEYWORDS = PHYS_PARAM_KEYWORDS + EMBED_NO_WD_KEYWORDS + ("bias", "norm")


def resolve_width_scaled_lrs(
    model: nn.Module,
    lr: float,
    *,
    lr_phys: float = 0.0,
    auto_scale_lr: bool = False,
    lr_scale_exp: float = 0.5,
) -> Tuple[float, float, int]:
    """Compute (lr_mat, lr_phys, d_model) per phase2a_design.md Section 3.3.

    When auto_scale_lr=True:
      - 2D+ weight matrices use lr_mat = lr * (256 / d_model) ** lr_scale_exp
      - 1D physical scalars & task_coil/task_bias keep CONSTANT lr_phys (= lr_phys if >0 else lr)
    """
    d_model = int(getattr(model, "d_model", 256))
    if auto_scale_lr:
        lr_mat = float(lr) * ((256.0 / float(max(d_model, 1))) ** float(lr_scale_exp))
        resolved_phys = float(lr_phys) if lr_phys > 0.0 else float(lr)
    else:
        lr_mat = float(lr)
        resolved_phys = float(lr_phys) if lr_phys > 0.0 else float(lr)
    return lr_mat, resolved_phys, d_model


def build_adamw_optimizer(
    model: nn.Module,
    *,
    lr_max: float = 1e-3,
    lr_phys: Optional[float] = None,
    weight_decay: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Build 3-group AdamW separating 2D+ matrices, embeddings, and 1D physical scalars/coils."""
    lr_p = float(lr_max) if (lr_phys is None or lr_phys <= 0.0) else float(lr_phys)
    matrix_decay_params: List[nn.Parameter] = []
    embed_no_decay_params: List[nn.Parameter] = []
    phys_no_decay_params: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        is_phys_or_1d = (
            param.ndim < 2
            or any(kw in lname for kw in PHYS_PARAM_KEYWORDS)
            or "norm" in lname
            or lname.endswith(".bias")
            or lname == "bias"
        )
        if is_phys_or_1d:
            phys_no_decay_params.append(param)
        elif any(kw in lname for kw in EMBED_NO_WD_KEYWORDS):
            embed_no_decay_params.append(param)
        else:
            matrix_decay_params.append(param)

    groups: List[Dict[str, Any]] = []
    if matrix_decay_params:
        groups.append(
            {"name": "matrix_decay", "params": matrix_decay_params, "lr": float(lr_max), "lr_max": float(lr_max), "weight_decay": weight_decay}
        )
    if embed_no_decay_params:
        groups.append(
            {"name": "embed_no_decay", "params": embed_no_decay_params, "lr": float(lr_max), "lr_max": float(lr_max), "weight_decay": 0.0}
        )
    if phys_no_decay_params:
        groups.append(
            {"name": "phys_no_decay", "params": phys_no_decay_params, "lr": lr_p, "lr_max": lr_p, "weight_decay": 0.0}
        )
    return torch.optim.AdamW(groups, lr=float(lr_max), betas=betas, eps=eps)


def step_optimizer_lrs(
    optimizer: torch.optim.Optimizer,
    step_idx_0: int,
    total_steps: int,
    fallback_lr_max: float,
) -> Tuple[float, float]:
    """Update every param group with its own cosine-warmup peak lr_max; return (lr_mat, lr_phys)."""
    lr_mat_cur = cosine_warmup_lr(step_idx_0, total_steps, fallback_lr_max)
    lr_phys_cur = lr_mat_cur
    for pg in optimizer.param_groups:
        peak = float(pg.get("lr_max", fallback_lr_max))
        val = cosine_warmup_lr(step_idx_0, total_steps, peak)
        pg["lr"] = val
        if pg.get("name") == "phys_no_decay":
            lr_phys_cur = val
        elif pg.get("name") == "matrix_decay":
            lr_mat_cur = val
    return lr_mat_cur, lr_phys_cur


def cosine_warmup_lr(
    step: int,
    total_steps: int,
    lr_max: float,
    *,
    warmup_frac: float = 0.05,
    min_lr_ratio: float = 0.05,
) -> float:
    warmup_steps = max(1, int(round(total_steps * warmup_frac)))
    if step < warmup_steps:
        return lr_max * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_max * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _clean_param_key(key: str) -> str:
    """Normalize torch.compile OptimizedModule keys by stripping '_orig_mod.' segments."""
    nk = key.replace("._orig_mod.", ".")
    if nk.startswith("_orig_mod."):
        nk = nk[len("_orig_mod.") :]
    return nk


def clean_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Return a checkpoint-clean state_dict with any torch.compile '_orig_mod.' segments stripped."""
    return {_clean_param_key(k): v.detach().cpu() for k, v in model.state_dict().items()}


def load_clean_state_dict(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    """Load a clean state_dict into either an eager or block-compiled model."""
    target_keys = list(model.state_dict().keys())
    clean_to_target = {_clean_param_key(tk): tk for tk in target_keys}
    remapped = {clean_to_target.get(_clean_param_key(k), k): v for k, v in state_dict.items()}
    model.load_state_dict(remapped)


class ModelEMA:
    """Exponential Moving Average over floating-point model parameters (torch.compile-safe)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {
            _clean_param_key(k): v.detach().clone().float()
            for k, v in model.state_dict().items()
            if torch.is_floating_point(v)
        }
        self._backup: Optional[Dict[str, torch.Tensor]] = None

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            ck = _clean_param_key(k)
            if ck in self.shadow:
                self.shadow[ck].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def state_dict(self) -> Dict[str, Any]:
        return {"decay": self.decay, "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()}}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.shadow = {_clean_param_key(k): v.clone() for k, v in state["shadow"].items()}

    @contextlib.contextmanager
    def apply(self, model: nn.Module):
        sd = model.state_dict()
        clean_to_raw = {_clean_param_key(rk): rk for rk in sd.keys()}
        backup = {
            clean_to_raw[ck]: sd[clean_to_raw[ck]].detach().clone()
            for ck in self.shadow
            if ck in clean_to_raw
        }
        for ck, s_val in self.shadow.items():
            rk = clean_to_raw.get(ck)
            if rk is not None:
                sd[rk].copy_(s_val.to(device=sd[rk].device, dtype=sd[rk].dtype))
        try:
            yield model
        finally:
            sd_after = model.state_dict()
            for rk, b_val in backup.items():
                sd_after[rk].copy_(b_val)


# ---------------------------------------------------------------------------
# Self-Contained Mock LoopModel (Zero Dependency on Wave 2A for Smoke Tests)
# ---------------------------------------------------------------------------

@dataclass
class MockLoopOutput:
    logits: torch.Tensor
    all_logits: Optional[torch.Tensor] = None
    trajectory: Optional[torch.Tensor] = None
    aux_logits: Optional[torch.Tensor] = None
    aux_metrics: Dict[str, torch.Tensor] = field(default_factory=dict)


class _MockLoopBlock(nn.Module):
    """Lightweight contractive residual+attention block for end-to-end pipeline smoke tests."""

    def __init__(self, d_model: int, n_heads: int = 4, num_edge_types: int = 0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ff1 = nn.Linear(d_model, d_model * 2, bias=False)
        self.ff2 = nn.Linear(d_model * 2, d_model, bias=False)
        self.edge_bias = (
            nn.Embedding(num_edge_types, n_heads) if num_edge_types > 0 else None
        )
        self.alpha = nn.Parameter(torch.tensor(0.25))
        self.beta = nn.Parameter(torch.tensor(0.15))

    def forward(
        self,
        h: torch.Tensor,
        x_inj: torch.Tensor,
        *,
        causal: bool = False,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = h.shape
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if edge_attr is not None and self.edge_bias is not None:
            # [B, L, L, H] -> [B, H, L, L]
            eb = self.edge_bias(edge_attr).permute(0, 3, 1, 2)
            scores = scores + eb
        if causal:
            mask = torch.triu(
                torch.ones(seq_len, seq_len, device=h.device, dtype=torch.bool), diagonal=1
            )
            scores = scores.masked_fill(mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        upd = self.proj(attn_out) + self.ff2(F.silu(self.ff1(h)))
        # Mild contractive relaxation toward input anchor so A3 attractor probe exercises cleanly
        h_next = (1.0 - torch.sigmoid(self.beta) * 0.25) * h + torch.tanh(self.alpha) * 0.2 * torch.tanh(upd) + 0.15 * x_inj
        return h_next


class MockLoopModel(nn.Module):
    """Minimal LoopModelProtocol-compliant model for offline smoke testing without Wave 2A."""

    supports_structured_tokens: bool = True
    is_fixed_depth: bool = False
    zero_ln: bool = True

    def __init__(
        self,
        vocab_size: int,
        out_classes: int,
        aux_classes: int = 0,
        d_model: int = 64,
        n_heads: int = 4,
        max_seq_len: int = 128,
        num_edge_types: int = 0,
        feature_dims: Optional[List[int]] = None,
        input_mode: str = "tokens",
        in_features: Optional[int] = None,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.feature_dims = feature_dims
        self.input_mode = input_mode
        self.use_rope = use_rope
        if input_mode == "continuous":
            feat_dim = in_features if in_features is not None else vocab_size
            self.input_proj = nn.Linear(feat_dim, d_model, bias=False)
            self.feat_embs = None
            self.tok_emb = None
        elif feature_dims is not None:
            self.input_proj = None
            self.feat_embs = nn.ModuleList([nn.Embedding(fd, d_model) for fd in feature_dims])
            self.tok_emb = None
        else:
            self.input_proj = None
            self.feat_embs = None
            self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.encoder: Optional[nn.Module] = None
        self.edge_emb: Optional[nn.Module] = None
        self.loop_block = _MockLoopBlock(d_model, n_heads=n_heads, num_edge_types=num_edge_types)
        self.head = nn.Linear(d_model, out_classes, bias=False)
        self.aux_head = nn.Linear(d_model, aux_classes) if aux_classes > 0 else None

    def _embed(self, tokens: torch.Tensor, pos_ids: Optional[torch.Tensor]) -> torch.Tensor:
        if self.encoder is not None:
            x = self.encoder(tokens)
        elif self.input_mode == "continuous" and self.input_proj is not None:
            x = self.input_proj(tokens.to(self.input_proj.weight.dtype))
        elif tokens.ndim == 3 and self.feat_embs is not None:
            x = sum(emb(tokens[..., i]) for i, emb in enumerate(self.feat_embs))
        else:
            assert self.tok_emb is not None
            x = self.tok_emb(tokens)
        if self.use_rope:
            if pos_ids is None:
                pos_ids = torch.arange(tokens.shape[1], device=tokens.device).unsqueeze(0)
            x = x + self.pos_emb(pos_ids.clamp(0, self.pos_emb.num_embeddings - 1))
        return x

    def forward(
        self,
        tokens: torch.Tensor,
        num_loops: int,
        *,
        pos_ids: Optional[torch.Tensor] = None,
        causal: bool = False,
        edge_attr: Optional[torch.Tensor] = None,
        step_inputs: Optional[torch.Tensor] = None,
        return_all_logits: bool = False,
        return_trajectory: bool = False,
    ) -> MockLoopOutput:
        x0 = self._embed(tokens, pos_ids)
        h = x0
        traj_list: Optional[List[torch.Tensor]] = [h] if return_trajectory else None
        logits_list: Optional[List[torch.Tensor]] = [] if return_all_logits else None
        aux_list: Optional[List[torch.Tensor]] = [] if self.aux_head is not None else None

        for t in range(num_loops):
            if step_inputs is not None:
                x_inj = self._embed(step_inputs[t], pos_ids)
            else:
                x_inj = x0
            h = self.loop_block(h, x_inj, causal=causal, edge_attr=edge_attr)
            if traj_list is not None:
                traj_list.append(h)
            if logits_list is not None:
                logits_list.append(self.head(h))
            if aux_list is not None and self.aux_head is not None:
                aux_list.append(self.aux_head(h.mean(dim=1)))

        final_logits = logits_list[-1] if logits_list else self.head(h)
        all_logits = torch.stack(logits_list, dim=0) if logits_list is not None else None
        trajectory = torch.stack(traj_list, dim=0) if traj_list is not None else None
        aux_logits = torch.stack(aux_list, dim=0) if aux_list is not None else None

        return MockLoopOutput(
            logits=final_logits,
            all_logits=all_logits,
            trajectory=trajectory,
            aux_logits=aux_logits,
            aux_metrics={},
        )


# ---------------------------------------------------------------------------
# Model Instantiation, Parameter Counting, Zero-LN Audit & FLOPs Measurement
# ---------------------------------------------------------------------------

def instantiate_model(
    model_name: str,
    task: TaskBundle,
    *,
    use_mock: bool = False,
    use_rope_override: Optional[bool] = None,
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    extra = dict(extra_kwargs or {})
    # Resolve RoPE cleanly: explicit CLI override > model_kwargs / _norope suffix > task.default_use_rope
    if use_rope_override is not None:
        extra["use_rope"] = bool(use_rope_override)
    elif "use_rope" not in extra and not model_name.strip().lower().endswith("_norope"):
        extra["use_rope"] = bool(getattr(task, "default_use_rope", True))

    if use_mock or model_name == "mock":
        return MockLoopModel(
            vocab_size=task.vocab_size,
            out_classes=task.out_classes,
            aux_classes=task.aux_classes,
            d_model=int(extra.get("d_model", 64)),
            n_heads=int(extra.get("n_heads", 4)),
            max_seq_len=max(task.max_seq_len, 128),
            num_edge_types=task.num_edge_types,
            feature_dims=task.feature_dims,
            input_mode=task.input_mode,
            in_features=task.in_features,
            use_rope=bool(extra.get("use_rope", True)),
        )

    from models import build_model  # Imported dynamically from Wave 2A's models/ package

    candidate_kwargs: Dict[str, Any] = {
        "vocab_size": task.vocab_size,
        "out_classes": task.out_classes,
        "aux_classes": task.aux_classes,
        "causal": task.causal,
        "num_edge_types": task.num_edge_types,
        "feature_dims": task.feature_dims,
        "max_seq_len": task.max_seq_len,
        "input_mode": task.input_mode,
        "in_features": task.in_features,
        "task_name": task.name,
        **extra,
    }

    sig = inspect.signature(build_model)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        filtered = candidate_kwargs
    else:
        filtered = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}

    model = build_model(model_name, **filtered)

    # For m2_lattice_iter, attach the continuous 6->32->H pairwise Gram MLP to model.edge_emb
    # (outside loop_block and excluded from P_core -> 100% Zero-LN clean & zero edits to models/)
    if task.head_type == "lattice_iter" and hasattr(model, "edge_emb"):
        lb = getattr(model, "loop_block", None)
        n_heads = int(getattr(lb, "H", getattr(lb, "n_heads", 8)))
        model.edge_emb = lattice_iter_task.ContinuousEdgeBiasEncoder(
            in_dim=lattice_iter_task.EDGE_FEAT_DIM,
            hidden_dim=32,
            n_heads=n_heads,
        )
    return model


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (p_core, p_total). Uses models.count_core_params when available."""
    p_total = sum(p.numel() for p in model.parameters())
    if hasattr(model, "count_core_params") and callable(model.count_core_params):
        return int(model.count_core_params()), int(p_total)
    try:
        from models import count_core_params as _models_core_params

        if not isinstance(model, MockLoopModel):
            return int(_models_core_params(model)), int(p_total)
    except Exception:
        pass
    # Standard definition: exclude input encoders/embeddings and output/aux readout heads
    non_core_tokens = ("encoder", "input_proj", "emb", "embed", "head", "unembed", "lm_head", "aux_head")
    p_core = 0
    for name, p in model.named_parameters():
        lname = name.lower()
        if any(tok in lname for tok in non_core_tokens):
            continue
        p_core += p.numel()
    return int(p_core), int(p_total)


def audit_zero_ln_fallback(model: nn.Module) -> bool:
    """Verify zero forbidden normalization modules/AST calls inside model.loop_block.

    MUST be called BEFORE enable_block_compile() so AST source inspection sees the eager class.
    """
    for mod_name in ("models", "diagnostics"):
        try:
            pkg = __import__(mod_name, fromlist=["audit_zero_ln"])
            audit_fn = getattr(pkg, "audit_zero_ln", None)
            if callable(audit_fn):
                res = audit_fn(model)
                if hasattr(res, "passed"):
                    return bool(res.passed)
                if isinstance(res, dict):
                    return bool(res.get("passed", res.get("zero_ln_verified", False)))
                return bool(res)
        except Exception:
            pass

    core = getattr(model, "loop_block", model)
    forbidden_types: Tuple[type, ...] = (
        nn.LayerNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
    )
    if hasattr(nn, "RMSNorm"):
        forbidden_types = forbidden_types + (nn.RMSNorm,)
    for _, mod in core.named_modules():
        if isinstance(mod, forbidden_types):
            return False
        cls_name = mod.__class__.__name__.lower()
        if "layernorm" in cls_name or "rmsnorm" in cls_name:
            return False
    return True


def enable_block_compile_safe(model: nn.Module, *, dynamic: bool = True) -> bool:
    """Compile ONLY the recurrent loop_block (must be called AFTER audit_zero_ln & FLOPs)."""
    if hasattr(model, "enable_block_compile") and callable(model.enable_block_compile):
        sig = inspect.signature(model.enable_block_compile)
        if "dynamic" in sig.parameters:
            model.enable_block_compile(dynamic=dynamic)
        else:
            model.enable_block_compile()
        return True
    if hasattr(model, "loop_block") and isinstance(model.loop_block, nn.Module) and hasattr(torch, "compile"):
        model.loop_block = torch.compile(model.loop_block, dynamic=dynamic, mode="default")
        return True
    return False


@contextlib.contextmanager
def uncompiled_loop_block(model: nn.Module):
    """Temporarily unwrap a torch.compile'd loop_block (e.g. for eager FP32 Tier A3 hooks)."""
    target = getattr(model, "_mt_model", None)
    holder = target.backbone if target is not None else getattr(model, "backbone", model)
    lb = getattr(holder, "loop_block", None)
    had_orig = lb is not None and hasattr(lb, "_orig_mod")
    had_flag = hasattr(holder, "_use_compiled_block") and bool(getattr(holder, "_use_compiled_block"))
    had_compiled_attr = getattr(holder, "_compiled_loop_block", None) is not None
    saved_compiled_attr = getattr(holder, "_compiled_loop_block", None) if had_compiled_attr else None

    if had_orig:
        holder.loop_block = lb._orig_mod
    if had_flag:
        holder._use_compiled_block = False
    if had_compiled_attr:
        holder._compiled_loop_block = None
    try:
        yield
    finally:
        if had_orig:
            holder.loop_block = lb
        if had_flag:
            holder._use_compiled_block = True
        if had_compiled_attr:
            holder._compiled_loop_block = saved_compiled_attr


def _select_model_tokens(model: nn.Module, batch: Dict[str, Any], device: torch.device) -> torch.Tensor:
    if "structured_tokens" in batch and getattr(model, "supports_structured_tokens", False):
        return batch["structured_tokens"].to(device)
    return batch["tokens"].to(device)


def _select_model_edge_attr(
    model: nn.Module,
    batch: Dict[str, Any],
    device: torch.device,
) -> Optional[torch.Tensor]:
    if "edge_feat" in batch and lattice_iter_task.model_uses_continuous_edge_encoder(model):
        return batch["edge_feat"].to(device)
    if "edge_attr" in batch:
        return batch["edge_attr"].to(device)
    return None


def measure_flops_per_forward(
    model: nn.Module,
    task: TaskBundle,
    sample_batch: Dict[str, Any],
    num_loops: int,
    device: torch.device,
) -> Optional[float]:
    """Measure exact forward FLOPs using torch.utils.flop_counter.FlopCounterMode."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        return None

    model.eval()
    tokens = _select_model_tokens(model, sample_batch, device)
    pos_ids = sample_batch["pos_ids"].to(device) if "pos_ids" in sample_batch else None
    edge_attr = _select_model_edge_attr(model, sample_batch, device)
    step_inputs = sample_batch["step_inputs"].to(device) if "step_inputs" in sample_batch else None

    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model(
                tokens,
                num_loops=num_loops,
                pos_ids=pos_ids,
                causal=task.causal,
                edge_attr=edge_attr,
                step_inputs=step_inputs,
                return_all_logits=False,
                return_trajectory=False,
            )
        return float(fc.get_total_flops())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Unified Step Loss (Last-4-Step Deep Supervision + Task-Specific Aux Losses)
# ---------------------------------------------------------------------------

DEEP_SUP_WEIGHTS_4 = (0.1, 0.2, 0.3, 0.4)


def _deep_sup_steps_and_weights(
    out: Any,
    *,
    use_deep_sup: bool = True,
) -> List[Tuple[torch.Tensor, float]]:
    """Return list of (logits_step, weight) for last-4-step deep supervision."""
    all_logits = getattr(out, "all_logits", None)
    if not use_deep_sup or all_logits is None or all_logits.shape[0] <= 1:
        return [(out.logits, 1.0)]

    k = min(4, int(all_logits.shape[0]))
    raw_w = DEEP_SUP_WEIGHTS_4[-k:]
    w_sum = sum(raw_w)
    return [(all_logits[-k + i], raw_w[i] / w_sum) for i in range(k)]


def compute_training_step_loss(
    model: nn.Module,
    task: TaskBundle,
    batch: Dict[str, Any],
    num_loops: int,
    ce_loss_fn: Callable[..., torch.Tensor],
    device: torch.device,
    *,
    use_bf16: bool = True,
    aux_weight: float = 0.25,
    sudoku_clue_weight: float = 0.10,
    dag_barrier_scale: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run forward pass and compute exact task loss in FP32."""
    tokens = _select_model_tokens(model, batch, device)
    pos_ids = batch["pos_ids"].to(device) if "pos_ids" in batch else None
    edge_attr = _select_model_edge_attr(model, batch, device)
    step_inputs = batch["step_inputs"].to(device) if "step_inputs" in batch else None

    if task.head_type in ("echo", "echo_strict"):
        num_loops = int(batch["num_loops"])

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else contextlib.nullcontext()
    )

    with amp_ctx:
        out = model(
            tokens,
            num_loops=num_loops,
            pos_ids=pos_ids,
            causal=task.causal,
            edge_attr=edge_attr,
            step_inputs=step_inputs,
            return_all_logits=True,
            return_trajectory=False,
        )

    # All loss calculations strictly in FP32
    metrics: Dict[str, float] = {"num_loops": float(num_loops)}

    if task.head_type == "echo":
        payload = batch["payload"].to(device)  # [B, 4]
        aux_targets = batch["aux_targets"].to(device)
        aux_mask = batch["aux_mask"].to(device)

        sym_logits = out.logits[:, : echo_task.NUM_PAYLOAD_SYMBOLS, : echo_task.PAYLOAD_CLASSES].float()
        main_loss = ce_loss_fn(
            sym_logits.reshape(-1, echo_task.PAYLOAD_CLASSES), payload.reshape(-1)
        )
        aux_logits = echo_task.extract_echo_aux_logits(out)
        aux_loss, aux_acc = echo_task.compute_aux_parity_loss_and_acc(aux_logits, aux_targets, aux_mask)
        total_loss = main_loss + aux_weight * aux_loss
        metrics["main_loss"] = float(main_loss.item())
        metrics["aux_loss"] = float(aux_loss.item())
        metrics["aux_acc"] = float(aux_acc)
        return total_loss, metrics

    if task.head_type == "echo_strict":
        payload = batch["payload"].to(device)  # [B, 4]
        aux_targets = batch["aux_targets"].to(device)
        aux_mask = batch["aux_mask"].to(device)

        sym_logits = out.logits[:, : echo_task.NUM_PAYLOAD_SYMBOLS, : echo_task.PAYLOAD_CLASSES].float()
        main_loss = ce_loss_fn(
            sym_logits.reshape(-1, echo_task.PAYLOAD_CLASSES), payload.reshape(-1)
        )
        aux_logits = echo_strict_task.extract_echo_strict_aux_logits(out)
        aux_loss, aux_acc = echo_strict_task.compute_aux_mod4_loss_and_acc(
            aux_logits, aux_targets, aux_mask
        )
        total_loss = main_loss + aux_weight * aux_loss
        metrics["main_loss"] = float(main_loss.item())
        metrics["aux_loss"] = float(aux_loss.item())
        metrics["aux_acc"] = float(aux_acc)
        return total_loss, metrics

    if task.head_type in ("classification", "lattice_svp"):
        targets = batch["targets"].to(device)  # [B, L]
        steps_w = _deep_sup_steps_and_weights(out, use_deep_sup=True)
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        for step_logits, w in steps_w:
            sl = step_logits[..., : task.out_classes].float()
            total_loss = total_loss + w * ce_loss_fn(sl.reshape(-1, task.out_classes), targets.reshape(-1))
        metrics["main_loss"] = float(total_loss.item())
        return total_loss, metrics

    if task.head_type == "mod_lin":
        targets = batch["targets"].to(device)  # [B, N]
        n_vars = int(batch["n_vars"])
        steps_w = _deep_sup_steps_and_weights(out, use_deep_sup=True)
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        for step_logits, w in steps_w:
            total_loss = total_loss + w * math_suite.compute_mod_lin_loss(
                step_logits, targets, n_vars, loss_fn=ce_loss_fn
            )
        metrics["main_loss"] = float(total_loss.item())
        return total_loss, metrics

    if task.head_type == "sudoku":
        targets = batch["targets"].to(device)  # [B, 81] in 0..8
        blank_mask = batch["blank_mask"].to(device)  # [B, 81] bool
        clue_mask = ~blank_mask
        steps_w = _deep_sup_steps_and_weights(out, use_deep_sup=True)
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        for step_logits, w in steps_w:
            sl = step_logits.float()
            if sl.shape[-1] == 10:
                sl = sl[..., 1:10]
            else:
                sl = sl[..., : sudoku_task.OUT_CLASSES]
            per_cell = ce_loss_fn(
                sl.reshape(-1, sudoku_task.OUT_CLASSES), targets.reshape(-1), reduction="none"
            ).view_as(targets)
            blank_loss = per_cell[blank_mask].mean() if blank_mask.any() else torch.zeros((), device=device)
            clue_loss = per_cell[clue_mask].mean() if clue_mask.any() else torch.zeros((), device=device)
            total_loss = total_loss + w * (blank_loss + sudoku_clue_weight * clue_loss)
        metrics["main_loss"] = float(total_loss.item())
        return total_loss, metrics

    if task.head_type == "pointer":
        leaders = batch["leader_targets"].to(device)
        cofuse = batch["cofuse_targets"].to(device)
        r_sram = batch["r_sram"].to(device) if "r_sram" in batch else None
        m_heavy = batch["m_heavy"].to(device) if "m_heavy" in batch else None
        a_dag = batch["a_dag"].to(device) if "a_dag" in batch else None
        a_reach = batch["a_reach"].to(device) if "a_reach" in batch else None
        steps_w = _deep_sup_steps_and_weights(out, use_deep_sup=True)
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        last_ptr = 0.0
        last_cf = 0.0
        last_cap = 0.0
        last_op = 0.0
        last_cyc = 0.0
        for step_logits, w in steps_w:
            step_tot, ptr_l, cf_l, l_cap, l_op, l_cyc = gpu_fusion_task.compute_gpu_fusion_loss(
                step_logits,
                leaders,
                cofuse,
                loss_fn=ce_loss_fn,
                cofuse_weight=aux_weight,
                r_sram=r_sram,
                m_heavy=m_heavy,
                a_dag=a_dag,
                a_reach=a_reach,
                barrier_scale=dag_barrier_scale,
                return_barriers=True,
            )
            total_loss = total_loss + w * step_tot
            last_ptr = float(ptr_l.item())
            last_cf = float(cf_l.item())
            last_cap = float(l_cap.item())
            last_op = float(l_op.item())
            last_cyc = float(l_cyc.item())
        metrics["ptr_loss"] = last_ptr
        metrics["cofuse_loss"] = last_cf
        if dag_barrier_scale > 0.0:
            metrics["l_cap"] = last_cap
            metrics["l_op"] = last_op
            metrics["l_cyc"] = last_cyc
        return total_loss, metrics

    if task.head_type == "lattice_iter":
        steps_w = _deep_sup_steps_and_weights(out, use_deep_sup=True)
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        last_lm: Dict[str, float] = {}
        for step_logits, w in steps_w:
            step_tot, lm = lattice_iter_task.compute_lattice_iter_loss(
                step_logits, batch, loss_fn=ce_loss_fn, phys_weight=aux_weight
            )
            total_loss = total_loss + w * step_tot
            last_lm = lm
        metrics.update(last_lm)
        return total_loss, metrics

    raise ValueError(f"Unsupported head_type: {task.head_type!r}")


# ---------------------------------------------------------------------------
# Tier A3: Exact Taylor Attractor Evaluator (Strict FP32, All 5 Gates)
# ---------------------------------------------------------------------------

def _centered_erank_cos_dirichlet(z: torch.Tensor) -> Tuple[float, float, float]:
    """Compute centered spectral-entropy erank_c, mean pairwise cos_sim, and Dirichlet energy.

    Args:
        z: [B, L, D] FP32 tensor.
    """
    z = z.float()
    bsz, seq_len, dim = z.shape
    eps = 1e-12

    # 1. Centered effective rank (Roy & Vetterli 2007)
    z_mean = z.mean(dim=1, keepdim=True)
    z_centered = z - z_mean
    svals = torch.linalg.svdvals(z_centered)  # [B, min(L, D)]
    probs = svals / (svals.sum(dim=-1, keepdim=True) + eps)
    entropy = -(probs * torch.log(probs + eps)).sum(dim=-1)
    erank_c = torch.exp(entropy).mean().item()

    # 2. Mean pairwise token cosine similarity (i != j)
    z_norm = z / (z.norm(dim=-1, keepdim=True) + eps)
    cos_mat = torch.bmm(z_norm, z_norm.transpose(1, 2))  # [B, L, L]
    off_diag_sum = cos_mat.sum(dim=(1, 2)) - torch.diagonal(cos_mat, dim1=1, dim2=2).sum(dim=-1)
    cos_sim = (off_diag_sum / max(seq_len * (seq_len - 1), 1)).mean().item()

    # 3. Normalized Dirichlet energy in [0, 1]
    num = (z_centered * z_centered).sum(dim=(1, 2))
    den = (z * z).sum(dim=(1, 2)) + eps
    dirichlet = (num / den).mean().item()

    return float(erank_c), float(cos_sim), float(dirichlet)


def _find_loop_module(model: nn.Module) -> Optional[nn.Module]:
    """Locate recurrent loop module for perturbation injection hook (unwrapping torch.compile)."""
    for attr in ("loop_block", "block", "core", "recurrent_block", "layer"):
        mod = getattr(model, attr, None)
        if isinstance(mod, nn.Module):
            return getattr(mod, "_orig_mod", mod)
    return None


def _perturb_state_obj(obj: Any, scale: float, gen: torch.Generator) -> Any:
    """Inject isotropic Gaussian perturbation of exact relative Frobenius norm `scale`."""
    if isinstance(obj, torch.Tensor) and obj.ndim >= 2 and torch.is_floating_point(obj):
        noise = torch.randn(obj.shape, device=obj.device, dtype=obj.dtype, generator=gen)
        obj_norm = obj.float().norm().clamp_min(1e-12)
        noise_norm = noise.float().norm().clamp_min(1e-12)
        return obj + (scale * (obj_norm / noise_norm)).to(obj.dtype) * noise
    if isinstance(obj, tuple) and len(obj) > 0:
        first = _perturb_state_obj(obj[0], scale, gen)
        return (first,) + obj[1:]
    if isinstance(obj, list) and len(obj) > 0:
        first = _perturb_state_obj(obj[0], scale, gen)
        return [first] + obj[1:]
    return obj


@torch.no_grad()
def evaluate_a3_attractor(
    model: nn.Module,
    task: TaskBundle,
    device: torch.device,
    *,
    num_instances: int = 256,
    t_max: int = 128,
    perturb_t0: int = 32,
    perturb_t1: int = 64,
    perturb_scale: float = 0.20,
    micro_batch_size: int = 64,
    seed: int = 777,
) -> Dict[str, Any]:
    """Run exact Tier A3 Taylor Attractor Evaluation in strict FP32 (all 5 gates)."""
    if task.a3_data_fn is None:
        return {"supported": False, "reason": f"Task {task.name} has no Tier A3 attractor protocol."}

    orig_dtype = next(model.parameters()).dtype
    model_eval = model
    # Unwrap torch.compile if present
    if hasattr(model_eval, "_orig_mod"):
        model_eval = model_eval._orig_mod
    model_eval.eval()
    model_eval.float()

    a3_pkg = task.a3_data_fn(num_instances=num_instances)
    id_batch_full = a3_pkg["id_batch"]
    ood_batch_full = a3_pkg["ood_batch"]
    score_fn = a3_pkg["score_fn"]
    causal = bool(a3_pkg["causal"])

    eval_ts = [t for t in (4, 8, 12, 16, 24, 32, 48, 64, 96, 128) if t <= t_max]
    if t_max not in eval_ts:
        eval_ts.append(t_max)

    def _slice_batch(b: Dict[str, Any], s: int, e: int) -> Dict[str, Any]:
        out_b: Dict[str, Any] = {}
        for k, v in b.items():
            if isinstance(v, torch.Tensor):
                out_b[k] = v[s:e]
            else:
                out_b[k] = v
        return out_b

    def _run_unroll(batch_full: Dict[str, Any], track_geometry: bool) -> Dict[str, Any]:
        n_total = int(batch_full["tokens"].shape[0])
        diff_sq_sum = torch.zeros(t_max, dtype=torch.float64)
        norm_sq_sum = torch.zeros(t_max, dtype=torch.float64)
        kl_sum = torch.zeros(max(t_max - 1, 1), dtype=torch.float64)
        kl_cnt = 0

        acc_sum: Dict[int, float] = {t: 0.0 for t in eval_ts}
        z_snapshots: Dict[int, List[torch.Tensor]] = {t: [] for t in (16, 64, t_max) if t <= t_max}
        has_traj = True

        for start in range(0, n_total, micro_batch_size):
            end = min(start + micro_batch_size, n_total)
            mb = _slice_batch(batch_full, start, end)
            bsz = end - start
            inp = _select_model_tokens(model_eval, mb, device)
            pos = mb["pos_ids"].to(device) if "pos_ids" in mb else None
            ea = _select_model_edge_attr(model_eval, mb, device)

            out = model_eval(
                inp,
                num_loops=t_max,
                pos_ids=pos,
                causal=causal,
                edge_attr=ea,
                return_all_logits=True,
                return_trajectory=track_geometry,
            )

            all_logits = out.all_logits
            if all_logits is None:
                # Fixed-depth model: repeat final logits
                all_logits = out.logits.unsqueeze(0).expand(t_max, -1, -1, -1)

            for t in eval_ts:
                step_l = all_logits[t - 1]
                acc_sum[t] += score_fn(step_l, mb) * bsz

            if track_geometry:
                # Stepwise KL convergence between p^(t) and p^(t-1)
                if task.head_type == "pointer":
                    n_nodes = int(mb["n_nodes"])
                    ptr_all, _ = gpu_fusion_task.extract_pointer_and_cofuse_logits(all_logits, n_nodes)
                    log_p = F.log_softmax(ptr_all.float(), dim=-1)
                elif task.head_type == "lattice_iter":
                    _, piv_all, _ = lattice_iter_task.extract_lattice_iter_heads(all_logits)
                    log_p = F.log_softmax(piv_all.float(), dim=-1).unsqueeze(-2)
                else:
                    log_p = F.log_softmax(all_logits.float(), dim=-1)
                p = log_p.exp()
                # KL(p^(t) || p^(t-1)) = sum p^(t) * (log p^(t) - log p^(t-1)), safe for masked -inf logits
                kl_terms = torch.where(
                    p[1:] > 0.0,
                    p[1:] * (log_p[1:] - log_p[:-1]),
                    torch.zeros_like(p[1:]),
                )
                kl_steps = kl_terms.sum(dim=-1).clamp_min(0.0).mean(dim=(1, 2))  # [T-1]
                kl_sum += kl_steps.cpu().double() * bsz
                kl_cnt += bsz

                if out.trajectory is not None:
                    z = out.trajectory.float()  # [T+1, B, L, D]
                    diffs = z[1:] - z[:-1]  # [T, B, L, D]
                    diff_sq_sum += (diffs * diffs).sum(dim=(1, 2, 3)).cpu().double()
                    norm_sq_sum += (z[1:] * z[1:]).sum(dim=(1, 2, 3)).cpu().double()
                    for snap_t in z_snapshots:
                        z_snapshots[snap_t].append(z[snap_t].cpu())
                else:
                    has_traj = False

        acc_curve = {f"T{t}": acc_sum[t] / max(n_total, 1) for t in eval_ts}
        res: Dict[str, Any] = {"acc_curve": acc_curve}

        if track_geometry:
            delta_kl = (kl_sum / max(kl_cnt, 1)).tolist()
            res["delta_kl_16"] = float(delta_kl[min(14, len(delta_kl) - 1)])
            res["delta_kl_64"] = float(delta_kl[min(62, len(delta_kl) - 1)])
            res["delta_kl_128"] = float(delta_kl[-1])
            res["trajectory_available"] = has_traj
            if has_traj:
                delta_h = (torch.sqrt(diff_sq_sum) / (torch.sqrt(norm_sq_sum) + 1e-12)).tolist()
                res["delta_h_16"] = float(delta_h[min(15, len(delta_h) - 1)])
                res["delta_h_64"] = float(delta_h[min(63, len(delta_h) - 1)])
                res["delta_h_128"] = float(delta_h[-1])
                res["delta_h_curve_sampled"] = {f"T{t}": round(delta_h[t - 1], 6) for t in eval_ts}

                for snap_t, chunks in z_snapshots.items():
                    z_cat = torch.cat(chunks, dim=0)  # [N, L, D]
                    er, cs, de = _centered_erank_cos_dirichlet(z_cat)
                    res[f"erank_c_{snap_t}"] = er
                    res[f"cos_sim_{snap_t}"] = cs
                    res[f"dirichlet_{snap_t}"] = de

                if 16 in z_snapshots and t_max in z_snapshots:
                    res["erank_ratio_128_16"] = res[f"erank_c_{t_max}"] / max(res["erank_c_16"], 1e-12)

                # Inter-input separation S_inter(64) on random distinct pairs (a, b)
                if 64 in z_snapshots:
                    z64 = torch.cat(z_snapshots[64], dim=0)  # [N, L, D]
                    n_s = z64.shape[0]
                    rng = np.random.default_rng(seed + 11)
                    n_pairs = min(1024, n_s * 4)
                    idx_a = rng.integers(0, n_s, size=n_pairs)
                    idx_b = (idx_a + rng.integers(1, max(n_s, 2), size=n_pairs)) % n_s
                    za = z64[idx_a]
                    zb = z64[idx_b]
                    num = (za - zb).flatten(1).norm(dim=1)
                    den = 0.5 * (za.flatten(1).norm(dim=1) + zb.flatten(1).norm(dim=1)) + 1e-12
                    res["s_inter_64"] = float((num / den).mean().item())
        return res

    # 1. Run ID unroll (with full geometry + rank/Dirichlet/KL/S_inter) and OOD-Hard unroll (accuracy)
    with uncompiled_loop_block(model_eval):
        id_res = _run_unroll(id_batch_full, track_geometry=True)
        ood_res = _run_unroll(ood_batch_full, track_geometry=False)

        # 2. Basin of Attraction Probe: 20% perturbation at t0=32 -> continue to t1=64
        loop_mod = _find_loop_module(model_eval)
        eta_num_sq = 0.0
        eta_den_sq = 0.0
        z32_norm_sq = 0.0
        pred_match = 0.0
        pred_total = 0.0
        basin_available = False

        if loop_mod is not None and perturb_t1 <= t_max:
            n_total = int(id_batch_full["tokens"].shape[0])
            gen = torch.Generator(device=device)
            gen.manual_seed(seed + 32)

            for start in range(0, n_total, micro_batch_size):
                end = min(start + micro_batch_size, n_total)
                mb = _slice_batch(id_batch_full, start, end)
                inp = _select_model_tokens(model_eval, mb, device)
                pos = mb["pos_ids"].to(device) if "pos_ids" in mb else None
                ea = _select_model_edge_attr(model_eval, mb, device)

                out_clean = model_eval(
                    inp,
                    num_loops=perturb_t1,
                    pos_ids=pos,
                    causal=causal,
                    edge_attr=ea,
                    return_all_logits=False,
                    return_trajectory=True,
                )

                call_counter = {"n": 0}
                hook_fired = {"ok": False}

                def _perturb_hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
                    call_counter["n"] += 1
                    if call_counter["n"] == perturb_t0:
                        hook_fired["ok"] = True
                        return _perturb_state_obj(output, perturb_scale, gen)
                    return output

                handle = loop_mod.register_forward_hook(_perturb_hook)
                try:
                    out_pert = model_eval(
                        inp,
                        num_loops=perturb_t1,
                        pos_ids=pos,
                        causal=causal,
                        edge_attr=ea,
                        return_all_logits=False,
                        return_trajectory=True,
                    )
                finally:
                    handle.remove()

                if hook_fired["ok"] and out_clean.trajectory is not None and out_pert.trajectory is not None:
                    basin_available = True
                    z_c = out_clean.trajectory.float()
                    z_p = out_pert.trajectory.float()
                    d32 = z_p[perturb_t0] - z_c[perturb_t0]
                    d64 = z_p[perturb_t1] - z_c[perturb_t1]
                    eta_den_sq += float((d32 * d32).sum().item())
                    eta_num_sq += float((d64 * d64).sum().item())
                    z32_norm_sq += float((z_c[perturb_t0] * z_c[perturb_t0]).sum().item())

                    if task.head_type == "pointer":
                        n_nodes = int(mb["n_nodes"])
                        p_c, _ = gpu_fusion_task.extract_pointer_and_cofuse_logits(out_clean.logits, n_nodes)
                        p_p, _ = gpu_fusion_task.extract_pointer_and_cofuse_logits(out_pert.logits, n_nodes)
                        pred_c = p_c.argmax(dim=-1)
                        pred_p = p_p.argmax(dim=-1)
                    elif task.head_type == "mod_lin":
                        n_vars = int(mb["n_vars"])
                        _, col_c = math_suite.extract_mod_lin_col_logits(out_clean.logits, n_vars)
                        _, col_p = math_suite.extract_mod_lin_col_logits(out_pert.logits, n_vars)
                        pred_c = col_c.argmax(dim=-1)
                        pred_p = col_p.argmax(dim=-1)
                    elif task.head_type == "lattice_iter":
                        _, piv_c, sh_c = lattice_iter_task.extract_lattice_iter_heads(out_clean.logits)
                        _, piv_p, sh_p = lattice_iter_task.extract_lattice_iter_heads(out_pert.logits)
                        pred_c = torch.cat([piv_c.argmax(dim=-1, keepdim=True), sh_c.argmax(dim=-1).flatten(1)], dim=1)
                        pred_p = torch.cat([piv_p.argmax(dim=-1, keepdim=True), sh_p.argmax(dim=-1).flatten(1)], dim=1)
                    else:
                        pred_c = out_clean.logits.argmax(dim=-1)
                        pred_p = out_pert.logits.argmax(dim=-1)
                    pred_match += float((pred_c == pred_p).float().sum().item())
                    pred_total += float(pred_c.numel())

    eta_return = math.sqrt(eta_num_sq) / (math.sqrt(eta_den_sq) + 1e-12) if basin_available else float("nan")
    actual_perturb_rel = math.sqrt(eta_den_sq) / (math.sqrt(z32_norm_sq) + 1e-12) if basin_available else float("nan")
    pred_recovery = (pred_match / max(pred_total, 1.0)) if basin_available else float("nan")

    # 3. Evaluate All 5 Exact Taylor Attractor Gates
    acc_id_16 = id_res["acc_curve"].get("T16", 0.0)
    acc_id_64 = id_res["acc_curve"].get("T64", 0.0)
    acc_id_128 = id_res["acc_curve"].get(f"T{t_max}", 0.0)
    srr_64 = acc_id_64 / max(acc_id_16, 1e-12)
    srr_128 = acc_id_128 / max(acc_id_16, 1e-12)

    acc_ood_16 = ood_res["acc_curve"].get("T16", 0.0)
    acc_ood_64 = ood_res["acc_curve"].get("T64", 0.0)
    delta_ood = acc_ood_64 - acc_ood_16

    delta_h_16 = id_res.get("delta_h_16", float("nan"))
    delta_h_64 = id_res.get("delta_h_64", float("nan"))
    delta_h_128 = id_res.get("delta_h_128", float("nan"))
    erank_ratio = id_res.get("erank_ratio_128_16", float("nan"))
    cos_128 = id_res.get(f"cos_sim_{t_max}", float("nan"))
    dir_128 = id_res.get(f"dirichlet_{t_max}", float("nan"))
    s_inter_64 = id_res.get("s_inter_64", float("nan"))

    gate1 = bool(not math.isnan(delta_h_64) and delta_h_64 < 0.05 and delta_h_128 < delta_h_16)
    gate2 = bool(
        not math.isnan(erank_ratio)
        and erank_ratio >= 0.50
        and cos_128 < 0.75
        and dir_128 > 0.20
    )
    gate3 = bool(
        basin_available
        and eta_return < 0.50
        and pred_recovery >= 0.90
        and not math.isnan(s_inter_64)
        and s_inter_64 >= 0.25
    )
    gate4 = bool(acc_id_16 > 0.0 and srr_128 >= 0.98)
    gate5 = bool(delta_ood > 0.05)

    # Restore original model dtype
    model_eval.to(dtype=orig_dtype)

    return {
        "supported": True,
        "t_max": int(t_max),
        "num_instances": int(id_batch_full["tokens"].shape[0]),
        "delta_h_16": delta_h_16,
        "delta_h_64": delta_h_64,
        "delta_h_128": delta_h_128,
        "delta_h_curve_sampled": id_res.get("delta_h_curve_sampled", {}),
        "delta_kl_16": id_res.get("delta_kl_16"),
        "delta_kl_64": id_res.get("delta_kl_64"),
        "delta_kl_128": id_res.get("delta_kl_128"),
        "erank_c_16": id_res.get("erank_c_16"),
        "erank_c_128": id_res.get(f"erank_c_{t_max}"),
        "erank_ratio_128_16": erank_ratio,
        "cos_sim_128": cos_128,
        "dirichlet_128": dir_128,
        "basin_available": basin_available,
        "actual_perturb_rel": actual_perturb_rel,
        "eta_return": eta_return,
        "pred_recovery": pred_recovery,
        "s_inter_64": s_inter_64,
        "id_acc_curve": id_res["acc_curve"],
        "ood_acc_curve": ood_res["acc_curve"],
        "srr_64": float(srr_64),
        "srr_128": float(srr_128),
        "delta_ood_64_16": float(delta_ood),
        "gates": {
            "gate1_contraction": gate1,
            "gate2_non_collapse": gate2,
            "gate3_attractor_basin": gate3,
            "gate4_stability_8x": gate4,
            "gate5_useful_ood_depth": gate5,
        },
        "a3_pass": bool(gate1 and gate2 and gate3 and gate4 and gate5),
    }


# ---------------------------------------------------------------------------
# Inference-Time Adaptive-Halting Evaluator (Native Early-Exit + Fallback)
# ---------------------------------------------------------------------------

def _model_accepts_halt_args(model: nn.Module) -> bool:
    """Check whether the model (or underlying MultiTaskLoopModel backbone) natively supports halt_tol."""
    mt = getattr(model, "_mt_model", None)
    target = mt.backbone if mt is not None else getattr(model, "_orig_mod", model)
    sig = inspect.signature(target.forward)
    return "halt_tol" in sig.parameters


def _extract_native_halt_stats(out: Any, t_max: int, batch_size: int) -> Tuple[float, float]:
    """Extract (sum_loops_used, sum_halted_count) from native LoopOutput.aux_metrics."""
    am = getattr(out, "aux_metrics", None) or {}
    loops_t = None
    for k in ("loops_used", "num_loops_used", "halt_steps", "effective_loops", "mean_loops"):
        if k in am and am[k] is not None:
            loops_t = am[k]
            break

    halted_t = None
    for k in ("halted", "halt_mask", "halted_mask", "early_halted"):
        if k in am and am[k] is not None:
            halted_t = am[k]
            break

    if loops_t is not None:
        if isinstance(loops_t, torch.Tensor):
            if loops_t.ndim >= 1 and loops_t.numel() == batch_size:
                loops_f = loops_t.detach().float()
                sum_loops = float(loops_f.sum().item())
                if halted_t is None:
                    sum_halted = float((loops_f < float(t_max)).float().sum().item())
                else:
                    ht = halted_t.detach().float() if isinstance(halted_t, torch.Tensor) else torch.tensor(float(halted_t))
                    sum_halted = float(ht.sum().item()) if ht.numel() == batch_size else float(ht.item()) * batch_size
                return sum_loops, sum_halted
            val = float(loops_t.detach().float().mean().item())
        else:
            val = float(loops_t)
        sum_loops = val * batch_size
        if halted_t is not None:
            h_val = float(halted_t.detach().float().mean().item()) if isinstance(halted_t, torch.Tensor) else float(halted_t)
            sum_halted = h_val * batch_size
        else:
            sum_halted = float(batch_size) if val < float(t_max) else 0.0
        return sum_loops, sum_halted

    # Fallback: infer batch-level actual loop count from step_norm / all_logits / trajectory
    t_actual = t_max
    if "step_norm" in am and isinstance(am["step_norm"], torch.Tensor):
        t_actual = int(am["step_norm"].shape[0])
    elif getattr(out, "all_logits", None) is not None:
        t_actual = int(out.all_logits.shape[0])
    elif getattr(out, "trajectory", None) is not None:
        t_actual = max(1, int(out.trajectory.shape[0]) - 1)
    return float(t_actual * batch_size), float(batch_size if t_actual < t_max else 0)


@torch.no_grad()
def evaluate_adaptive_halting(
    model: nn.Module,
    task: TaskBundle,
    device: torch.device,
    *,
    halt_tol: float,
    halt_min_loops: int = 4,
    t_max: int = 64,
    num_instances: int = 256,
    batch_size: int = 64,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """Evaluate adaptive halting on ID & OOD splits at max budget T_max.

    Uses native `model(..., halt_tol=..., halt_min_loops=...)` when supported (measuring true
    wall-clock speedup vs. fixed-T), and falls back to exact trajectory-residual simulation
    when evaluating models without native early-exit support.
    """
    if task.a3_data_fn is None:
        return {
            "supported": False,
            "reason": f"Task {task.name} has fixed streaming horizon (no adaptive halting split).",
        }

    model.eval()
    pkg = task.a3_data_fn(num_instances=num_instances)
    score_fn = pkg["score_fn"]
    causal = bool(pkg["causal"])
    native = _model_accepts_halt_args(model)

    def _slice_batch(b: Dict[str, Any], s: int, e: int) -> Dict[str, Any]:
        return {k: (v[s:e] if isinstance(v, torch.Tensor) else v) for k, v in b.items()}

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    amp_ctx_factory = (
        (lambda: torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16))
        if (use_bf16 and device.type == "cuda")
        else contextlib.nullcontext
    )

    split_results: Dict[str, Dict[str, Any]] = {}
    for split_label, batch_full in (("ID", pkg["id_batch"]), ("OOD", pkg["ood_batch"])):
        n_total = int(batch_full["tokens"].shape[0])
        fixed_acc_sum = 0.0
        halt_acc_sum = 0.0
        loops_sum = 0.0
        halted_sum = 0.0
        fixed_time_s = 0.0
        halt_time_s = 0.0

        # 1 warmup microbatch so CUDA kernels / compiled blocks are warm before timing
        wb = _slice_batch(batch_full, 0, min(batch_size, n_total))
        w_inp = _select_model_tokens(model, wb, device)
        w_pos = wb["pos_ids"].to(device) if "pos_ids" in wb else None
        w_ea = _select_model_edge_attr(model, wb, device)
        with amp_ctx_factory():
            model(
                w_inp,
                num_loops=min(8, t_max),
                pos_ids=w_pos,
                causal=causal,
                edge_attr=w_ea,
                return_all_logits=False,
                return_trajectory=False,
            )
            if native:
                model(
                    w_inp,
                    num_loops=min(8, t_max),
                    pos_ids=w_pos,
                    causal=causal,
                    edge_attr=w_ea,
                    halt_tol=halt_tol,
                    halt_min_loops=halt_min_loops,
                    return_all_logits=False,
                    return_trajectory=False,
                )
        _sync()

        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            bsz = end - start
            mb = _slice_batch(batch_full, start, end)
            inp = _select_model_tokens(model, mb, device)
            pos = mb["pos_ids"].to(device) if "pos_ids" in mb else None
            ea = _select_model_edge_attr(model, mb, device)

            if native:
                # Timed fixed-T baseline
                _sync()
                t0 = time.perf_counter()
                with amp_ctx_factory():
                    out_fixed = model(
                        inp,
                        num_loops=t_max,
                        pos_ids=pos,
                        causal=causal,
                        edge_attr=ea,
                        return_all_logits=False,
                        return_trajectory=False,
                    )
                _sync()
                fixed_time_s += time.perf_counter() - t0
                fixed_acc_sum += score_fn(out_fixed.logits.float(), mb) * bsz

                # Timed native adaptive-halting pass
                _sync()
                t1 = time.perf_counter()
                with amp_ctx_factory():
                    out_halt = model(
                        inp,
                        num_loops=t_max,
                        pos_ids=pos,
                        causal=causal,
                        edge_attr=ea,
                        halt_tol=halt_tol,
                        halt_min_loops=halt_min_loops,
                        return_all_logits=False,
                        return_trajectory=False,
                    )
                _sync()
                halt_time_s += time.perf_counter() - t1
                halt_acc_sum += score_fn(out_halt.logits.float(), mb) * bsz
                b_loops, b_halted = _extract_native_halt_stats(out_halt, t_max, bsz)
                loops_sum += b_loops
                halted_sum += b_halted
            else:
                # Universal trajectory-residual simulation fallback
                with amp_ctx_factory():
                    out = model(
                        inp,
                        num_loops=t_max,
                        pos_ids=pos,
                        causal=causal,
                        edge_attr=ea,
                        return_all_logits=True,
                        return_trajectory=True,
                    )
                fixed_acc_sum += score_fn(out.logits.float(), mb) * bsz
                if out.trajectory is not None and out.all_logits is not None:
                    z = out.trajectory.float()  # [T+1, B, L, D]
                    diffs = (z[1:] - z[:-1]).flatten(2).norm(dim=-1)  # [T, B]
                    norms = z[1:].flatten(2).norm(dim=-1).clamp_min(1e-12)
                    rel = diffs / norms  # [T, B]

                    chosen_logits = []
                    for b_i in range(bsz):
                        t_stop = t_max
                        for t_s in range(max(1, halt_min_loops), t_max + 1):
                            if float(rel[t_s - 1, b_i].item()) <= halt_tol:
                                t_stop = t_s
                                break
                        loops_sum += float(t_stop)
                        if t_stop < t_max:
                            halted_sum += 1.0
                        chosen_logits.append(out.all_logits[t_stop - 1, b_i])
                    halt_logits = torch.stack(chosen_logits, dim=0)
                    halt_acc_sum += score_fn(halt_logits.float(), mb) * bsz
                else:
                    halt_acc_sum += score_fn(out.logits.float(), mb) * bsz
                    loops_sum += float(t_max * bsz)

        mean_loops = loops_sum / max(n_total, 1)
        halt_frac = halted_sum / max(n_total, 1)
        loop_speedup = float(t_max) / max(mean_loops, 1e-6)
        wall_speedup = (fixed_time_s / max(halt_time_s, 1e-9)) if (native and halt_time_s > 0.0) else loop_speedup

        split_results[split_label] = {
            "t_max": int(t_max),
            "halt_tol": float(halt_tol),
            "halt_min_loops": int(halt_min_loops),
            "mode": "native_early_exit" if native else "trajectory_simulated",
            "halt_acc": float(halt_acc_sum / max(n_total, 1)),
            "fixed_T_acc": float(fixed_acc_sum / max(n_total, 1)),
            "acc_delta_vs_fixed_T": float((halt_acc_sum - fixed_acc_sum) / max(n_total, 1)),
            "mean_loops_used": float(mean_loops),
            "halt_frac": float(halt_frac),
            "speedup_vs_fixed_T": float(wall_speedup),
            "loop_speedup_vs_fixed_T": float(loop_speedup),
            "fixed_wall_ms": round(fixed_time_s * 1000.0, 2) if native else None,
            "halt_wall_ms": round(halt_time_s * 1000.0, 2) if native else None,
        }

    return {
        "supported": True,
        "native_early_exit": native,
        "halt_tol": float(halt_tol),
        "halt_min_loops": int(halt_min_loops),
        "t_max": int(t_max),
        "splits": split_results,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plasma/Spinor Looped Transformer Trainer & Evaluator")
    p.add_argument("--task", type=str, required=True, help=f"Task name/alias ({', '.join(list_tasks())})")
    p.add_argument("--model", type=str, default="B1", help="Model name for models.build_model (or 'mock')")
    p.add_argument("--mock-model", action="store_true", help="Use built-in MockLoopModel (smoke test)")
    p.add_argument("--model-kwargs", type=str, default="{}", help="JSON dict of extra kwargs for build_model")
    p.add_argument("--run-name", type=str, default="", help="Subdirectory under --results-dir")
    p.add_argument("--data-dir", type=str, default="data", help="Directory for cached task datasets")
    p.add_argument("--results-dir", type=str, default="results", help="Root directory for logs & checkpoints")
    p.add_argument("--seed", type=int, default=42)

    # Training recipe hyperparameters
    p.add_argument("--steps", type=int, default=0, help="Training steps (0 = task default)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3, help="Peak matrix LR (or d=256 base LR with --auto-scale-lr)")
    p.add_argument("--lr-phys", type=float, default=0.0, help="Peak LR for 1D physical scalars/coils (0 = constant --lr)")
    p.add_argument("--auto-scale-lr", action="store_true", help="Scale matrix LR by (256/d)^lr_scale_exp while holding lr_phys constant")
    p.add_argument("--lr-scale-exp", type=float, default=0.5, help="Width LR scaling exponent (0.5 default, 0.75 conservative muP floor)")
    p.add_argument("--wd", type=float, default=0.01, help="AdamW weight decay on 2D+ matrices")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--loss", type=str, default="ce", choices=("ce", "stablemax"))
    p.add_argument("--aux-weight", type=float, default=-1.0, help="Aux loss weight (<0 uses task.aux_loss_weight)")
    p.add_argument("--dag-barrier-weight", type=float, default=1.0, help="Physical constraint-barrier weight for b3_gpu_fusion (ramped 0->w over first 20%% steps)")
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay (e.g., 0.999; 0.0 disables)")
    p.add_argument("--t-min", type=int, default=0, help="Min randomized train loops (0 = task default)")
    p.add_argument("--t-max", type=int, default=0, help="Max randomized train loops (0 = task default)")
    rope_grp = p.add_mutually_exclusive_group()
    rope_grp.add_argument("--use-rope", dest="use_rope", action="store_true", default=None, help="Force RoPE ON")
    rope_grp.add_argument("--no-rope", dest="use_rope", action="store_false", help="Force RoPE OFF")
    p.add_argument("--no-bf16", action="store_true", help="Disable BF16 autocast (train in FP32)")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile(model, mode='default')")
    p.add_argument("--compile-block", action="store_true", help="Compile ONLY loop_block with dynamic=True (after Zero-LN audit)")

    # Logging, validation, evaluation, adaptive halting & Tier A3
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--val-interval", type=int, default=500)
    p.add_argument("--eval-only", action="store_true", help="Skip training; load --checkpoint and evaluate")
    p.add_argument("--checkpoint", type=str, default="", help="Checkpoint path to load")
    p.add_argument("--skip-full-eval", action="store_true", help="Skip full OOD eval after training")
    p.add_argument("--halt-tol", type=float, default=None, help="If set, run adaptive-halting eval with this relative residual tolerance")
    p.add_argument("--halt-min-loops", type=int, default=4, help="Min loops before adaptive halting triggers")
    p.add_argument("--halt-tmax", type=int, default=64, help="Max loop budget T_max for adaptive-halting eval")
    p.add_argument("--eval-a3", action="store_true", help="Run exact Tier A3 Taylor Attractor evaluator (FP32)")
    p.add_argument("--a3-instances", type=int, default=256)
    p.add_argument("--a3-tmax", type=int, default=128)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Optional dataset size overrides (handy for fast smoke tests)
    p.add_argument("--task-kwargs", type=str, default="{}", help="JSON dict of extra kwargs for build_task")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    seed_everything(args.seed)
    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")

    task_kwargs = json.loads(args.task_kwargs)
    model_kwargs = json.loads(args.model_kwargs)

    task = build_task(
        args.task,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        **task_kwargs,
    )

    total_steps = args.steps if args.steps > 0 else task.default_steps
    aux_weight = args.aux_weight if args.aux_weight >= 0.0 else float(getattr(task, "aux_loss_weight", 0.25))
    t_min = args.t_min if args.t_min > 0 else task.default_t_min
    t_max = args.t_max if args.t_max > 0 else task.default_t_max
    if t_max < t_min:
        t_max = t_min

    run_name = args.run_name or f"{args.model}_{task.name}_lr{args.lr:g}_seed{args.seed}"
    out_dir = Path(args.results_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_model = instantiate_model(
        args.model,
        task,
        use_mock=args.mock_model,
        use_rope_override=args.use_rope,
        extra_kwargs=model_kwargs,
    ).to(device)

    p_core, p_total = count_parameters(raw_model)
    zero_ln_verified = audit_zero_ln_fallback(raw_model)
    is_fixed_depth = bool(getattr(raw_model, "is_fixed_depth", False))

    ema = ModelEMA(raw_model, decay=args.ema) if args.ema > 0.0 else None

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        load_clean_state_dict(raw_model, ckpt["model_state_dict"])
        if ema is not None and "ema_state_dict" in ckpt and ckpt["ema_state_dict"] is not None:
            ema.load_state_dict(ckpt["ema_state_dict"])

    # Measure exact forward FLOPs on 1 sample batch BEFORE compilation
    iter_sig = inspect.signature(task.train_iter_fn)
    iter_kwargs: Dict[str, Any] = {"bsz": args.batch_size, "seed": args.seed + 1000}
    if "total_steps" in iter_sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in iter_sig.parameters.values()
    ):
        iter_kwargs["total_steps"] = total_steps
    train_iter = task.train_iter_fn(**iter_kwargs)
    first_batch = next(train_iter)
    ref_loops = (
        int(first_batch["num_loops"])
        if task.head_type in ("echo", "echo_strict")
        else max(1, (t_min + t_max) // 2)
    )
    flops_ref = measure_flops_per_forward(raw_model, task, first_batch, ref_loops, device)
    flops_per_loop = (flops_ref / max(ref_loops, 1)) if flops_ref is not None else None

    block_compiled = False
    model_for_train: nn.Module = raw_model
    if args.compile_block:
        block_compiled = enable_block_compile_safe(raw_model, dynamic=True)
    elif args.compile and not args.eval_only and hasattr(torch, "compile"):
        model_for_train = torch.compile(raw_model, mode="default")

    ce_loss_fn = make_ce_loss_fn(args.loss)
    lr_mat_peak, lr_phys_peak, model_d = resolve_width_scaled_lrs(
        raw_model,
        args.lr,
        lr_phys=args.lr_phys,
        auto_scale_lr=args.auto_scale_lr,
        lr_scale_exp=args.lr_scale_exp,
    )
    optimizer = build_adamw_optimizer(
        raw_model,
        lr_max=lr_mat_peak,
        lr_phys=lr_phys_peak,
        weight_decay=args.wd,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_curve: List[Dict[str, Any]] = []
    best_val_primary = -1e9
    t_start = time.perf_counter()

    if not args.eval_only:
        step_rng = np.random.default_rng(args.seed + 555)
        model_for_train.train()

        for step in range(1, total_steps + 1):
            batch = first_batch if step == 1 else next(train_iter)
            lr, lr_p_cur = step_optimizer_lrs(optimizer, step - 1, total_steps, lr_mat_peak)

            dag_barrier_scale = (
                float(args.dag_barrier_weight)
                * min(1.0, float(step) / max(0.20 * float(total_steps), 1.0))
                if (task.head_type == "pointer" and args.dag_barrier_weight > 0.0)
                else 0.0
            )

            num_loops = int(step_rng.integers(t_min, t_max + 1))
            optimizer.zero_grad(set_to_none=True)
            loss, step_metrics = compute_training_step_loss(
                model_for_train,
                task,
                batch,
                num_loops,
                ce_loss_fn,
                device,
                use_bf16=use_bf16,
                aux_weight=aux_weight,
                dag_barrier_scale=dag_barrier_scale,
            )
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip).item())
            optimizer.step()

            if ema is not None:
                ema.update(raw_model)

            do_log = (step % args.log_interval == 0) or (step == 1) or (step == total_steps)
            do_val = (step % args.val_interval == 0) or (step == total_steps)

            if do_log or do_val:
                entry: Dict[str, Any] = {
                    "step": step,
                    "loss": round(float(loss.item()), 5),
                    "lr": round(lr, 7),
                    "grad_norm": round(grad_norm, 5),
                    "elapsed_sec": round(time.perf_counter() - t_start, 2),
                }
                for mk, mv in step_metrics.items():
                    if mk != "num_loops":
                        entry[mk] = round(mv, 5)

                if do_val:
                    eval_ctx = ema.apply(raw_model) if ema is not None else contextlib.nullcontext()
                    with eval_ctx:
                        val_res = task.val_eval_fn(raw_model, device, batch_size=args.batch_size)
                    entry["val"] = {k: round(float(v), 5) for k, v in val_res.items()}
                    val_primary = float(val_res.get("val_primary", 0.0))
                    if val_primary > best_val_primary:
                        best_val_primary = val_primary
                        torch.save(
                            {
                                "step": step,
                                "model_state_dict": clean_state_dict(raw_model),
                                "ema_state_dict": ema.state_dict() if ema is not None else None,
                                "best_val_primary": best_val_primary,
                                "args": vars(args),
                                "task_name": task.name,
                            },
                            out_dir / "checkpoint_best.pt",
                        )
                    model_for_train.train()

                train_curve.append(entry)
                val_str = f" val={entry['val'].get('val_primary'):.4f}" if "val" in entry else ""
                print(
                    f"[{run_name}] step={step:5d}/{total_steps} loss={entry['loss']:.4f} "
                    f"gnorm={entry['grad_norm']:.3f} lr={lr:.2e}{val_str}",
                    flush=True,
                )

        torch.save(
            {
                "step": total_steps,
                "model_state_dict": clean_state_dict(raw_model),
                "ema_state_dict": ema.state_dict() if ema is not None else None,
                "best_val_primary": best_val_primary,
                "args": vars(args),
                "task_name": task.name,
            },
            out_dir / "checkpoint_last.pt",
        )

    wall_time_sec = time.perf_counter() - t_start
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**3))
        if device.type == "cuda"
        else 0.0
    )

    eval_summary: Dict[str, Any] = {}
    eval_adaptive_halting: Dict[str, Any] = {}
    diagnostics_a3: Dict[str, Any] = {}

    eval_ctx = ema.apply(raw_model) if ema is not None else contextlib.nullcontext()
    with eval_ctx:
        if not args.skip_full_eval:
            eval_summary = task.eval_fn(
                raw_model,
                device,
                batch_size=args.batch_size,
                is_fixed_depth=is_fixed_depth,
            )
        if args.halt_tol is not None:
            eval_adaptive_halting = evaluate_adaptive_halting(
                raw_model,
                task,
                device,
                halt_tol=args.halt_tol,
                halt_min_loops=args.halt_min_loops,
                t_max=args.halt_tmax,
                num_instances=args.a3_instances,
                batch_size=min(args.batch_size, 64),
                use_bf16=use_bf16,
            )
        if args.eval_a3:
            diagnostics_a3 = evaluate_a3_attractor(
                raw_model,
                task,
                device,
                num_instances=args.a3_instances,
                t_max=args.a3_tmax,
                seed=args.seed,
            )

    record: Dict[str, Any] = {
        "run_id": run_name,
        "model_name": "mock" if args.mock_model else args.model,
        "zero_ln_verified": zero_ln_verified,
        "compile_block": block_compiled,
        "p_core": p_core,
        "p_total": p_total,
        "flops_per_loop_b": flops_per_loop,
        "flops_ref_forward": flops_ref,
        "flops_ref_loops": ref_loops,
        "batch_size": args.batch_size,
        "task": task.name,
        "seed": args.seed,
        "d_model": model_d,
        "lr_max": lr_mat_peak,
        "lr_mat": lr_mat_peak,
        "lr_phys": lr_phys_peak,
        "auto_scale_lr": bool(args.auto_scale_lr),
        "use_rope_setting": args.use_rope if args.use_rope is not None else getattr(task, "default_use_rope", True),
        "dag_barrier_weight": float(args.dag_barrier_weight),
        "loss_type": args.loss,
        "aux_weight": aux_weight,
        "ema_decay": args.ema,
        "bf16": use_bf16,
        "t_range": [t_min, t_max],
        "steps": total_steps,
        "wall_time_sec": round(wall_time_sec, 3),
        "peak_vram_gb": round(peak_vram_gb, 4),
        "best_val_primary": round(best_val_primary, 5) if best_val_primary > -1e8 else None,
        "train_curve": train_curve,
        "eval_summary": eval_summary,
        "eval_adaptive_halting": eval_adaptive_halting,
        "diagnostics_A3": diagnostics_a3,
    }

    def _sanitize_json(obj: Any) -> Any:
        if isinstance(obj, float):
            return None if (math.isnan(obj) or math.isinf(obj)) else obj
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_sanitize_json(v) for v in obj]
        return obj

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(_sanitize_json(record), f, indent=2, allow_nan=False)

    print(
        f"[{run_name}] DONE wall={wall_time_sec:.2f}s peak_vram={peak_vram_gb:.3f}GB "
        f"p_core={p_core} zero_ln={zero_ln_verified} saved={out_dir / 'metrics.json'}",
        flush=True,
    )
    return record


if __name__ == "__main__":
    main()
