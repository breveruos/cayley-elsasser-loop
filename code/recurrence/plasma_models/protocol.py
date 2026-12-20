"""Standardized LoopModel protocol, parameter accounting, and Zero-LN compliance audit."""

from __future__ import annotations

import ast
import inspect
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class LoopOutput:
    """Uniform output container returned by every LoopModel."""

    logits: Tensor                              # [B, L, C_out] at final step T
    all_logits: Optional[Tensor] = None         # [T, B, L, C_out] if return_all_logits=True
    trajectory: Optional[Tensor] = None         # [T+1, B, L, D_obs] real isometric state z^(t), t=0..T
    aux_logits: Optional[Tensor] = None         # [T, B, C_aux] optional online step readout
    aux_metrics: Dict[str, Tensor] = field(default_factory=dict)


class RMSNorm(nn.Module):
    """FP32-accurate Root Mean Square Layer Normalization (used ONLY in norm-enabled baselines)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Parameter-free Rotary Position Embeddings supporting arbitrary explicit pos_ids [B, L]."""

    def __init__(self, dim: int, base: float = 10000.0, max_seq_len: int = 512) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE dim must be even, got {dim}")
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self.register_buffer("_cos_cache", torch.empty(0), persistent=False)
        self.register_buffer("_sin_cache", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        self._cos_cache = torch.cos(freqs)
        self._sin_cache = torch.sin(freqs)
        self._cached_len = seq_len

    def get_cos_sin(
        self,
        seq_len: int,
        pos_ids: Optional[Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[Tensor, Tensor]:
        if pos_ids is None:
            needed = seq_len
            if needed > self._cached_len or self._cos_cache.device != device:
                self._build_cache(max(needed, self._cached_len, 256), device=device)
            cos = self._cos_cache[:seq_len].to(dtype=dtype).view(1, 1, seq_len, -1)
            sin = self._sin_cache[:seq_len].to(dtype=dtype).view(1, 1, seq_len, -1)
            return cos, sin

        # Explicit pos_ids: [B, L] int64 (may carry random offsets in Task B1)
        pos_f = pos_ids.to(device=device, dtype=torch.float32)
        freqs = pos_f.unsqueeze(-1) * self.inv_freq.to(device).view(1, 1, -1)  # [B, L, dim/2]
        cos = torch.cos(freqs).to(dtype=dtype).unsqueeze(1)  # [B, 1, L, dim/2]
        sin = torch.sin(freqs).to(dtype=dtype).unsqueeze(1)
        return cos, sin

    def apply(
        self,
        q: Tensor,
        k: Tensor,
        pos_ids: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        # q, k: [B, H, L, dh]
        cos, sin = self.get_cos_sin(q.shape[-2], pos_ids, q.device, q.dtype)

        def _rot(x: Tensor) -> Tensor:
            x1 = x[..., 0::2]
            x2 = x[..., 1::2]
            out1 = x1 * cos - x2 * sin
            out2 = x1 * sin + x2 * cos
            return torch.stack((out1, out2), dim=-1).flatten(-2)

        return _rot(q), _rot(k)


def build_attn_mask(
    seq_len: int,
    causal: bool,
    edge_bias: Optional[Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Optional[Tensor], bool]:
    """Return (attn_mask, is_causal) safe for F.scaled_dot_product_attention.

    PyTorch forbids passing both is_causal=True and a non-None attn_mask, so when
    both causal masking and edge_bias are active, they are merged into one float mask.
    """
    if edge_bias is None:
        return None, causal

    bias = edge_bias.to(device=device, dtype=dtype)
    if not causal:
        return bias, False

    causal_mask = torch.triu(
        torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype),
        diagonal=1,
    )
    return bias + causal_mask.view(1, 1, seq_len, seq_len), False


class InputEncoder(nn.Module):
    """Unified input encoder supporting discrete tokens [B, L] and continuous [B, L, F]."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        input_mode: str = "tokens",
        in_features: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.input_mode = input_mode
        self.vocab_size = vocab_size
        self.d_model = d_model
        if input_mode == "tokens":
            self.tok_emb = nn.Embedding(vocab_size, d_model)
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=1.0 / math.sqrt(d_model))
            self.input_proj = None
        elif input_mode == "continuous":
            feat_dim = in_features if in_features is not None else vocab_size
            self.tok_emb = None
            self.input_proj = nn.Linear(feat_dim, d_model, bias=False)
            nn.init.normal_(self.input_proj.weight, mean=0.0, std=1.0 / math.sqrt(feat_dim))
        else:
            raise ValueError(f"Unsupported input_mode: {input_mode!r}")

    def forward(self, x: Tensor) -> Tensor:
        if self.input_mode == "tokens":
            if x.is_floating_point() and x.ndim == 3 and x.shape[-1] == self.d_model:
                return x
            return self.tok_emb(x.long())
        return self.input_proj(x.to(self.input_proj.weight.dtype))


class EdgeBiasEncoder(nn.Module):
    """Optional learned additive attention bias for discrete [B, L, L] edge relation IDs."""

    def __init__(self, num_edge_types: int, n_heads: int) -> None:
        super().__init__()
        self.num_edge_types = num_edge_types
        self.n_heads = n_heads
        self.emb = nn.Embedding(num_edge_types, n_heads)
        nn.init.zeros_(self.emb.weight)

    def forward(self, edge_attr: Optional[Tensor]) -> Optional[Tensor]:
        if edge_attr is None:
            return None
        if edge_attr.is_floating_point():
            if edge_attr.ndim == 3:
                return edge_attr.unsqueeze(1)
            return edge_attr
        # edge_attr: [B, L, L] int64 -> [B, H, L, L]
        return self.emb(edge_attr.long()).permute(0, 3, 1, 2).contiguous()


class LoopModel(nn.Module):
    """Abstract base class implementing the standardized Phase 1 benchmark protocol."""

    NON_CORE_ATTRS: Tuple[str, ...] = ("encoder", "tok_emb", "input_proj", "edge_emb", "head", "aux_head")

    d_model: int
    d_obs: int
    zero_ln: bool = False
    head_norm: bool = False
    loop_block: nn.Module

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
        raise NotImplementedError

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
        """Run T loops directly from an isometric state tensor z0 [B, L, D_obs] (for Tier A1)."""
        raise NotImplementedError

    def enable_block_compile(self, *, dynamic: bool = True, mode: str = "default") -> "LoopModel":
        """Compile ONLY self.loop_block so varying num_loops T never triggers recompilation."""
        raw = getattr(self.loop_block, "_orig_mod", self.loop_block)
        self.loop_block = torch.compile(raw, dynamic=dynamic, mode=mode)
        return self

    def non_core_param_ids(self) -> set[int]:
        ids: set[int] = set()
        for attr in self.NON_CORE_ATTRS:
            mod = getattr(self, attr, None)
            if isinstance(mod, nn.Module):
                for p in mod.parameters():
                    ids.add(id(p))
            elif isinstance(mod, nn.Parameter):
                ids.add(id(mod))
        return ids


def count_total_params(model: nn.Module) -> int:
    """Exact count of all trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_core_params(model: nn.Module) -> int:
    """Exact count of core non-embedding, non-head trainable parameters (P_core)."""
    if isinstance(model, LoopModel):
        excluded = model.non_core_param_ids()
    else:
        excluded = set()
        for name, p in model.named_parameters():
            top = name.split(".", 1)[0]
            if top in LoopModel.NON_CORE_ATTRS:
                excluded.add(id(p))
    return sum(p.numel() for p in model.parameters() if p.requires_grad and id(p) not in excluded)


FORBIDDEN_NORM_TYPES: Tuple[type, ...] = tuple(
    t
    for t in (
        nn.LayerNorm,
        getattr(nn, "RMSNorm", None),
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
        nn.LocalResponseNorm,
        RMSNorm,
    )
    if t is not None
)

FORBIDDEN_CLASS_SUBSTRINGS: Tuple[str, ...] = (
    "layernorm",
    "rmsnorm",
    "batchnorm",
    "groupnorm",
    "instancenorm",
    "qknorm",
)

FORBIDDEN_FUNC_CALLS: Tuple[str, ...] = (
    "layer_norm",
    "rms_norm",
    "batch_norm",
    "group_norm",
    "instance_norm",
    "normalize",
    "clamp",
    "clamp_",
    "clamp_min",
    "clamp_min_",
    "clamp_max",
    "clamp_max_",
    "clip",
    "clip_",
)


@dataclass
class ZeroLNAuditReport:
    """Structured result from automated Zero-LayerNorm AST + module compliance audit."""

    passed: bool
    declared_zero_ln: bool
    head_norm: bool
    forbidden_modules: List[str]
    forbidden_ast_calls: List[str]
    geometric_notes: List[str]
    unitary_zero_retraction_verified: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "declared_zero_ln": self.declared_zero_ln,
            "head_norm": self.head_norm,
            "forbidden_modules": self.forbidden_modules,
            "forbidden_ast_calls": self.forbidden_ast_calls,
            "geometric_notes": self.geometric_notes,
            "unitary_zero_retraction_verified": self.unitary_zero_retraction_verified,
        }


def _inspect_class_ast(cls: type) -> Tuple[List[str], List[str]]:
    """Inspect a module class's source AST for forbidden normalization/hard-clamp calls."""
    violations: List[str] = []
    notes: List[str] = []
    try:
        src = inspect.getsource(cls)
    except (OSError, TypeError):
        return violations, notes

    tree = ast.parse(src)

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.cur_method: str = "<class>"

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            prev = self.cur_method
            self.cur_method = node.name
            self.generic_visit(node)
            self.cur_method = prev

        def visit_Call(self, node: ast.Call) -> None:
            call_name: Optional[str] = None
            if isinstance(node.func, ast.Attribute):
                call_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                call_name = node.func.id

            if call_name in FORBIDDEN_FUNC_CALLS:
                violations.append(f"{cls.__name__}.{self.cur_method}:line{node.lineno}:{call_name}()")

            # Distinguish Candidate A's exact closed-form 2-spinor SL(2,C)->S^3 projective boost
            if call_name == "rsqrt" and self.cur_method == "_llg_boost":
                notes.append(
                    f"{cls.__name__}._llg_boost:line{node.lineno}: "
                    "Exact analytical SL(2,C)->S^3 2-spinor projective LLG boost (Theorem A1; "
                    "bypassed completely when alpha_max=0 in purely unitary U(2) mode)."
                )
            elif call_name == "sqrt" and self.cur_method in ("forward", "_mhd_step_core") and "TaylorHelicity" in cls.__name__:
                notes.append(
                    f"{cls.__name__}.{self.cur_method}:line{node.lineno}: "
                    "Exact 1-sqrt scalar topological helicity shell retraction H_k(B') -> H_{k,0} (Theorem C2)."
                )

            self.generic_visit(node)

    _Visitor().visit(tree)
    return violations, notes


def audit_zero_ln(model: nn.Module) -> ZeroLNAuditReport:
    """Automated Zero-LN gate checking model.loop_block submodules and AST.

    Also verifies for SpinorBlochPlasmaModel that alpha_max=0 purely unitary mode
    conserves ||psi|| == 1 with zero normalization/retraction of any kind.
    """
    loop_block = getattr(model, "loop_block", None)
    if loop_block is None:
        raise ValueError(f"Model {type(model).__name__} has no `loop_block` attribute to audit.")
    # Unwrap torch.compile OptimizedModule so compiled loop_blocks undergo full AST + submodule audit
    loop_block = getattr(loop_block, "_orig_mod", loop_block)

    forbidden_modules: List[str] = []
    forbidden_ast_calls: List[str] = []
    geometric_notes: List[str] = []
    inspected_classes: set[type] = set()

    for sub_name, sub_mod in loop_block.named_modules():
        cls = type(sub_mod)
        cls_lower = cls.__name__.lower()
        if isinstance(sub_mod, FORBIDDEN_NORM_TYPES) or any(s in cls_lower for s in FORBIDDEN_CLASS_SUBSTRINGS):
            forbidden_modules.append(f"{sub_name or '<root>'}:{cls.__name__}")

        if cls not in inspected_classes and cls.__module__ != "torch.nn.modules.linear" and not cls.__module__.startswith("torch.nn."):
            inspected_classes.add(cls)
            v, n = _inspect_class_ast(cls)
            forbidden_ast_calls.extend(v)
            geometric_notes.extend(n)

    # Extra verification for Candidate A: verify alpha_max=0 purely unitary mode needs zero retraction
    unitary_verified: Optional[bool] = None
    if hasattr(loop_block, "alpha_max") and hasattr(loop_block, "_u2_step"):
        try:
            with torch.no_grad():
                dev = next(loop_block.parameters()).device
                dtype = torch.float32
                B_sz, N_seq, K = 2, 8, loop_block.K
                raw = torch.randn(B_sz, N_seq, K, 4, device=dev, dtype=dtype)
                psi0 = raw / torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
                B_fld = torch.randn(B_sz, N_seq, K, 3, device=dev, dtype=dtype) * 2.0
                Phi = torch.randn(B_sz, N_seq, K, device=dev, dtype=dtype) * 2.0
                dt = torch.full((1, 1, K), 0.25, device=dev, dtype=dtype)
                psi = psi0
                for _ in range(20):
                    psi = loop_block._u2_step(psi, B_fld, Phi, dt)
                max_err = (torch.linalg.vector_norm(psi, dim=-1) - 1.0).abs().max().item()
                unitary_verified = max_err < 1e-5
                geometric_notes.append(
                    f"Purely unitary U(2) mode (alpha=0, zero retraction, 20 steps fp32): max| ||psi||-1 | = {max_err:.2e}"
                )
        except Exception as exc:  # pragma: no cover
            unitary_verified = False
            geometric_notes.append(f"Unitary verification failed: {exc}")

    declared_zero_ln = bool(getattr(model, "zero_ln", False))
    head_norm = bool(getattr(model, "head_norm", False))
    passed = (len(forbidden_modules) == 0) and (len(forbidden_ast_calls) == 0)
    if unitary_verified is False:
        passed = False

    return ZeroLNAuditReport(
        passed=passed,
        declared_zero_ln=declared_zero_ln,
        head_norm=head_norm,
        forbidden_modules=forbidden_modules,
        forbidden_ast_calls=forbidden_ast_calls,
        geometric_notes=geometric_notes,
        unitary_zero_retraction_verified=unitary_verified,
    )
