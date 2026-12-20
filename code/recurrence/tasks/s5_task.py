"""Task B1: Non-Abelian S_5 State Tracking & Z_120 Abelian Control.

Exact algebraic setup:
  - S_5: all 5! = 120 permutations in itertools.permutations(range(5)) lexicographical order.
    Identity element is ID 0 = (0, 1, 2, 3, 4).
    Composition MUL[a, b] = a o b where (a o b)(x) = a(b(x)).
  - Z_120 control: abelian addition MUL[a, b] = (a + b) % 120.
  - Causal prefix state tracking:
      x = (g_1, g_2, ..., g_L),  y_i = g_i o g_{i-1} o ... o g_1
  - Anti-confound positional protocol:
      During training (L in [4, 16]), sample per-sequence random start offset
      p_0 ~ Uniform{0, ..., MAX_POS - L} with MAX_POS = 64, passing
      pos_ids = [p_0, p_0 + 1, ..., p_0 + L - 1]. Every position 0..63 is seen in training.
  - Disjoint fixed evaluation sets (2,000 sequences per length):
      ID:  L in {8, 16}
      OOD: L in {24, 32, 48, 64}
    Evaluated across T in {16, 32, 64}, reporting Acc_final, Acc_all, SeqEM, and L_90.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

GROUP_ORDER = 120
A5_ORDER = 60
MAX_POS = 64

TRAIN_MIN_LEN = 4
TRAIN_MAX_LEN = 16
ID_EVAL_LENGTHS = (8, 16)
OOD_EVAL_LENGTHS = (24, 32, 48, 64)
EVAL_LOOPS = (16, 32, 64)


def _is_even_perm(perm: Tuple[int, ...]) -> bool:
    inv = 0
    n = len(perm)
    for i in range(n):
        pi = perm[i]
        for j in range(i + 1, n):
            if pi > perm[j]:
                inv += 1
    return (inv & 1) == 0


def build_s5_mul_table() -> np.ndarray:
    """Build exact 120x120 Cayley table for S_5: MUL[a, b] = a o b where (a o b)(x) = a(b(x))."""
    perms = list(itertools.permutations(range(5)))
    perm_to_id = {p: idx for idx, p in enumerate(perms)}
    mul = np.empty((GROUP_ORDER, GROUP_ORDER), dtype=np.int64)
    for a_idx, pa in enumerate(perms):
        for b_idx, pb in enumerate(perms):
            comp = (pa[pb[0]], pa[pb[1]], pa[pb[2]], pa[pb[3]], pa[pb[4]])
            mul[a_idx, b_idx] = perm_to_id[comp]
    return mul


def build_a5_mul_table() -> np.ndarray:
    """Build exact 60x60 Cayley table for A_5 (icosahedral alternating group, even perms of S_5)."""
    perms = [p for p in itertools.permutations(range(5)) if _is_even_perm(p)]
    assert len(perms) == A5_ORDER
    perm_to_id = {p: idx for idx, p in enumerate(perms)}
    mul = np.empty((A5_ORDER, A5_ORDER), dtype=np.int64)
    for a_idx, pa in enumerate(perms):
        for b_idx, pb in enumerate(perms):
            comp = (pa[pb[0]], pa[pb[1]], pa[pb[2]], pa[pb[3]], pa[pb[4]])
            mul[a_idx, b_idx] = perm_to_id[comp]
    return mul


def build_z120_mul_table() -> np.ndarray:
    """Build exact 120x120 Cayley table for abelian Z_120: MUL[a, b] = (a + b) % 120."""
    a = np.arange(GROUP_ORDER, dtype=np.int64)[:, None]
    b = np.arange(GROUP_ORDER, dtype=np.int64)[None, :]
    return (a + b) % GROUP_ORDER


S5_MUL = build_s5_mul_table()
A5_MUL = build_a5_mul_table()
Z120_MUL = build_z120_mul_table()


def get_mul_table(group: str) -> np.ndarray:
    if group == "s5":
        return S5_MUL
    if group == "a5":
        return A5_MUL
    if group == "z120":
        return Z120_MUL
    raise ValueError(f"Unknown group {group!r}; expected 's5', 'a5', or 'z120'.")


def get_group_order(group: str) -> int:
    return int(get_mul_table(group).shape[0])


def compute_prefix_products(tokens: np.ndarray, mul_table: np.ndarray) -> np.ndarray:
    """Compute dense prefix targets y_i = g_i o g_{i-1} o ... o g_1 for tokens [B, L]."""
    bsz, seq_len = tokens.shape
    targets = np.empty_like(tokens)
    state = tokens[:, 0].copy()
    targets[:, 0] = state
    for pos in range(1, seq_len):
        state = mul_table[tokens[:, pos], state]
        targets[:, pos] = state
    return targets


def _seq_hashes(tokens: np.ndarray) -> Set[bytes]:
    return {row.tobytes() for row in np.ascontiguousarray(tokens, dtype=np.uint8)}


def build_fixed_group_eval_sets(
    group: str = "s5",
    lengths: Sequence[int] = ID_EVAL_LENGTHS + OOD_EVAL_LENGTHS,
    num_samples: int = 2000,
    seed: Optional[int] = None,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """Generate deterministic fixed test sets (2,000 sequences per length)."""
    mul_table = get_mul_table(group)
    order = int(mul_table.shape[0])
    default_seeds = {"s5": 202601, "z120": 202602, "a5": 202603}
    base_seed = seed if seed is not None else default_seeds.get(group, 202609)
    eval_sets: Dict[int, Dict[str, torch.Tensor]] = {}

    for length in lengths:
        rng = np.random.default_rng(base_seed + length * 1009)
        tokens = rng.integers(0, order, size=(num_samples, length), dtype=np.int64)
        targets = compute_prefix_products(tokens, mul_table)
        pos_ids = np.broadcast_to(np.arange(length, dtype=np.int64)[None, :], (num_samples, length)).copy()
        eval_sets[int(length)] = {
            "tokens": torch.from_numpy(tokens),
            "targets": torch.from_numpy(targets),
            "pos_ids": torch.from_numpy(pos_ids),
        }
    return eval_sets


def group_train_iterator(
    group: str = "s5",
    batch_size: int = 256,
    seed: int = 2000,
    *,
    min_len: int = TRAIN_MIN_LEN,
    max_len: int = TRAIN_MAX_LEN,
    max_pos: int = MAX_POS,
    forbidden_hashes: Optional[Dict[int, Set[bytes]]] = None,
) -> Iterator[Dict[str, Any]]:
    """Infinite deterministic streaming generator with per-sequence random start offset pos_ids.

    Grouped by batch length L ~ Uniform{min_len..max_len} for 0% padding waste.
    Rejects any sample colliding with forbidden_hashes (exact zero-leakage guarantee).
    """
    mul_table = get_mul_table(group)
    order = int(mul_table.shape[0])
    rng = np.random.default_rng(seed)

    while True:
        length = int(rng.integers(min_len, max_len + 1))
        tokens = rng.integers(0, order, size=(batch_size, length), dtype=np.int64)

        if forbidden_hashes and length in forbidden_hashes:
            bad = forbidden_hashes[length]
            tokens_u8 = np.ascontiguousarray(tokens, dtype=np.uint8)
            for idx in range(batch_size):
                while tokens_u8[idx].tobytes() in bad:
                    new_row = rng.integers(0, order, size=(length,), dtype=np.int64)
                    tokens[idx] = new_row
                    tokens_u8[idx] = new_row.astype(np.uint8)

        targets = compute_prefix_products(tokens, mul_table)
        # Random starting position offset p_0 ~ Uniform{0, ..., max_pos - length}
        offsets = rng.integers(0, max_pos - length + 1, size=(batch_size, 1), dtype=np.int64)
        pos_ids = offsets + np.arange(length, dtype=np.int64)[None, :]

        yield {
            "tokens": torch.from_numpy(tokens),
            "targets": torch.from_numpy(targets),
            "pos_ids": torch.from_numpy(pos_ids),
            "length": length,
        }


def group_curriculum_train_iterator(
    group: str = "s5",
    batch_size: int = 256,
    seed: int = 2000,
    *,
    total_steps: int = 5000,
    max_pos: int = MAX_POS,
    forbidden_hashes: Optional[Dict[int, Set[bytes]]] = None,
) -> Iterator[Dict[str, Any]]:
    """Step-aware 3-stage length curriculum for S_5 / A_5 state tracking.

    Stages (by progress frac = step / total_steps):
      - [0%,  25%): L ~ Uniform{2, 3, 4}    (master exact pairwise/short group multiplication)
      - [25%, 50%): L ~ Uniform{2, ..., 8}  (intermediate multi-hop composition)
      - [50%, 100%]: L ~ Uniform{4, ..., 16} (full training horizon)
    Preserves random start-offset pos_ids in 0..63 (zero RoPE index OOD confound).
    """
    mul_table = get_mul_table(group)
    order = int(mul_table.shape[0])
    rng = np.random.default_rng(seed)
    denom = float(max(total_steps, 1))
    step = 0

    while True:
        frac = step / denom
        if frac < 0.25:
            lo, hi = 2, 4
        elif frac < 0.50:
            lo, hi = 2, 8
        else:
            lo, hi = 4, 16
        step += 1

        length = int(rng.integers(lo, hi + 1))
        tokens = rng.integers(0, order, size=(batch_size, length), dtype=np.int64)

        if forbidden_hashes and length in forbidden_hashes:
            bad = forbidden_hashes[length]
            tokens_u8 = np.ascontiguousarray(tokens, dtype=np.uint8)
            for idx in range(batch_size):
                while tokens_u8[idx].tobytes() in bad:
                    new_row = rng.integers(0, order, size=(length,), dtype=np.int64)
                    tokens[idx] = new_row
                    tokens_u8[idx] = new_row.astype(np.uint8)

        targets = compute_prefix_products(tokens, mul_table)
        offsets = rng.integers(0, max_pos - length + 1, size=(batch_size, 1), dtype=np.int64)
        pos_ids = offsets + np.arange(length, dtype=np.int64)[None, :]

        yield {
            "tokens": torch.from_numpy(tokens),
            "targets": torch.from_numpy(targets),
            "pos_ids": torch.from_numpy(pos_ids),
            "length": length,
        }


def build_forbidden_hash_map(eval_sets: Dict[int, Dict[str, torch.Tensor]]) -> Dict[int, Set[bytes]]:
    """Build exact byte-hash lookup table for zero-leakage verification."""
    return {
        length: _seq_hashes(data["tokens"].numpy())
        for length, data in eval_sets.items()
        if length <= TRAIN_MAX_LEN
    }


@torch.no_grad()
def evaluate_group_length_loops(
    model: nn.Module,
    eval_data: Dict[str, torch.Tensor],
    num_loops: int,
    device: torch.device,
    *,
    batch_size: int = 256,
    group_order: int = GROUP_ORDER,
) -> Dict[str, float]:
    """Evaluate Acc_final, Acc_all, and SeqEM for a single (length, num_loops) pair."""
    model.eval()
    tokens_all = eval_data["tokens"]
    targets_all = eval_data["targets"]
    pos_all = eval_data["pos_ids"]
    n_total, seq_len = tokens_all.shape

    final_correct = 0.0
    all_correct = 0.0
    seq_em_correct = 0.0

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        tok = tokens_all[start:end].to(device)
        tgt = targets_all[start:end].to(device)
        pos = pos_all[start:end].to(device)

        out = model(
            tok,
            num_loops=num_loops,
            pos_ids=pos,
            causal=True,
            return_all_logits=False,
            return_trajectory=False,
        )
        preds = out.logits[..., :group_order].argmax(dim=-1)
        matches = (preds == tgt)
        final_correct += matches[:, -1].float().sum().item()
        all_correct += matches.float().sum().item()
        seq_em_correct += matches.all(dim=-1).float().sum().item()

    return {
        "length": int(seq_len),
        "num_loops": int(num_loops),
        "acc_final": final_correct / max(n_total, 1),
        "acc_all": all_correct / max(n_total * seq_len, 1),
        "seq_em": seq_em_correct / max(n_total, 1),
    }


def evaluate_group_val(
    model: nn.Module,
    eval_sets: Dict[int, Dict[str, torch.Tensor]],
    device: torch.device,
    *,
    num_loops: int = 16,
    batch_size: int = 256,
    group_order: int = GROUP_ORDER,
) -> Dict[str, float]:
    """Fast ID validation on L=16 (and quick L=24 OOD sneak peek) during training."""
    r16 = evaluate_group_length_loops(
        model, eval_sets[16], num_loops, device, batch_size=batch_size, group_order=group_order
    )
    out = {
        "val_primary": r16["acc_final"],
        "ID_L16_acc_final": r16["acc_final"],
        "ID_L16_seq_em": r16["seq_em"],
    }
    if 24 in eval_sets:
        r24 = evaluate_group_length_loops(
            model, eval_sets[24], num_loops, device, batch_size=batch_size, group_order=group_order
        )
        out["OOD_L24_acc_final"] = r24["acc_final"]
        out["OOD_L24_seq_em"] = r24["seq_em"]
    return out


def evaluate_group_full(
    model: nn.Module,
    eval_sets: Dict[int, Dict[str, torch.Tensor]],
    device: torch.device,
    *,
    eval_loops: Sequence[int] = EVAL_LOOPS,
    id_lengths: Sequence[int] = ID_EVAL_LENGTHS,
    batch_size: int = 256,
    is_fixed_depth: bool = False,
    group_order: int = GROUP_ORDER,
) -> Dict[str, Any]:
    """Full B1 evaluation across all lengths L in {8,16,24,32,48,64} and loops T in {16,32,64}."""
    loops_to_run = (eval_loops[0],) if is_fixed_depth else tuple(eval_loops)
    grid: Dict[str, Dict[str, float]] = {}
    l90_by_t: Dict[str, int] = {}

    for t_loops in loops_to_run:
        best_l90 = 0
        for length in sorted(eval_sets.keys()):
            split_tag = "ID" if length in id_lengths else "OOD"
            res = evaluate_group_length_loops(
                model,
                eval_sets[length],
                t_loops,
                device,
                batch_size=batch_size,
                group_order=group_order,
            )
            grid[f"{split_tag}_L{length}_T{t_loops}"] = res
            if res["acc_final"] >= 0.90:
                best_l90 = max(best_l90, length)
        l90_by_t[f"L90_T{t_loops}"] = int(best_l90)

    return {
        "grid": grid,
        "L90": l90_by_t,
    }
