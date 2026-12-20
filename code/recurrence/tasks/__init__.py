"""Task Registry for Sudoku and Non-Abelian S5 Looped Recurrence Benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch

from . import s5_task, sudoku_task


@dataclass
class TaskBundle:
    """Standardized task interface consumed by train_eval.py and diagnostic harnesses."""

    name: str
    vocab_size: int
    out_classes: int
    aux_classes: int
    causal: bool
    feature_dims: Optional[List[int]]
    num_edge_types: int
    max_seq_len: int
    default_t_min: int
    default_t_max: int
    default_steps: int
    head_type: str  # "echo" | "echo_strict" | "classification" | "sudoku" | "pointer" | "mod_lin" | "lattice_svp" | "lattice_iter"
    train_iter_fn: Callable[..., Iterator[Dict[str, Any]]]
    val_eval_fn: Callable[..., Dict[str, Any]]
    eval_fn: Callable[..., Dict[str, Any]]
    a3_data_fn: Optional[Callable[..., Dict[str, Any]]] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    input_mode: str = "tokens"
    in_features: Optional[int] = None
    aux_loss_weight: float = 0.25
    default_use_rope: bool = True


TASK_ALIASES: Dict[str, str] = {
    "b1_s5": "b1_s5",
    "s5": "b1_s5",
    "b1": "b1_s5",
    "b1_s5_curr": "b1_s5_curr",
    "s5_curr": "b1_s5_curr",
    "b2a_sudoku": "b2a_sudoku",
    "sudoku": "b2a_sudoku",
    "b2a": "b2a_sudoku",
}


def list_tasks() -> List[str]:
    return ["b1_s5", "b1_s5_curr", "b2a_sudoku"]


def _build_group_bundle(group: str, *, curriculum: bool = False, **kwargs: Any) -> TaskBundle:
    if group == "a5":
        canonical = "b1_a5_curr"
    elif group == "s5":
        canonical = "b1_s5_curr" if curriculum else "b1_s5"
    else:
        canonical = "b1_z120"

    order = s5_task.get_group_order(group)
    eval_samples = int(kwargs.get("eval_samples", 2000))
    batch_size = int(kwargs.get("batch_size", 256))
    default_steps = 5000 if group in ("s5", "a5") else 3000

    eval_sets = s5_task.build_fixed_group_eval_sets(group=group, num_samples=eval_samples)
    forbidden = s5_task.build_forbidden_hash_map(eval_sets)

    def train_iter_fn(
        bsz: int = batch_size,
        seed: int = 2000,
        total_steps: int = default_steps,
        **_kw: Any,
    ) -> Iterator[Dict[str, Any]]:
        if curriculum:
            return s5_task.group_curriculum_train_iterator(
                group=group,
                batch_size=bsz,
                seed=seed,
                total_steps=total_steps,
                forbidden_hashes=forbidden,
            )
        return s5_task.group_train_iterator(
            group=group, batch_size=bsz, seed=seed, forbidden_hashes=forbidden
        )

    def val_eval_fn(model: torch.nn.Module, device: torch.device, **ev_kw: Any) -> Dict[str, Any]:
        return s5_task.evaluate_group_val(
            model,
            eval_sets,
            device,
            num_loops=ev_kw.get("num_loops", 16),
            batch_size=ev_kw.get("batch_size", batch_size),
            group_order=order,
        )

    def eval_fn(model: torch.nn.Module, device: torch.device, **ev_kw: Any) -> Dict[str, Any]:
        return s5_task.evaluate_group_full(
            model,
            eval_sets,
            device,
            batch_size=ev_kw.get("batch_size", batch_size),
            is_fixed_depth=ev_kw.get("is_fixed_depth", False),
            group_order=order,
        )

    def a3_data_fn(num_instances: int = 256) -> Dict[str, Any]:
        n_id = min(num_instances, eval_sets[16]["tokens"].shape[0])
        n_ood = min(num_instances, eval_sets[32]["tokens"].shape[0])
        id_batch = {k: v[:n_id] for k, v in eval_sets[16].items()}
        ood_batch = {k: v[:n_ood] for k, v in eval_sets[32].items()}

        def score_fn(logits: torch.Tensor, batch: Dict[str, Any]) -> float:
            preds = logits[..., :order].argmax(dim=-1)
            tgt = batch["targets"].to(preds.device)
            return float((preds[:, -1] == tgt[:, -1]).float().mean().item())

        return {"id_batch": id_batch, "ood_batch": ood_batch, "score_fn": score_fn, "causal": True}

    return TaskBundle(
        name=canonical,
        vocab_size=order,
        out_classes=order,
        aux_classes=0,
        causal=True,
        feature_dims=None,
        num_edge_types=0,
        max_seq_len=s5_task.MAX_POS,
        default_t_min=10,
        default_t_max=16,
        default_steps=default_steps,
        head_type="classification",
        train_iter_fn=train_iter_fn,
        val_eval_fn=val_eval_fn,
        eval_fn=eval_fn,
        a3_data_fn=a3_data_fn,
        meta={
            "group": group,
            "group_order": order,
            "curriculum": curriculum,
            "eval_samples_per_len": eval_samples,
            "id_lengths": list(s5_task.ID_EVAL_LENGTHS),
            "ood_lengths": list(s5_task.OOD_EVAL_LENGTHS),
        },
    )



def _build_sudoku_bundle(data_dir: str | Path, **kwargs: Any) -> TaskBundle:
    batch_size = int(kwargs.get("batch_size", 256))
    cache_path = Path(data_dir) / kwargs.get("cache_name", "b2a_sudoku.pt")
    dataset = sudoku_task.generate_or_load_sudoku_dataset(
        cache_path,
        n_train=int(kwargs.get("n_train", 8000)),
        n_id=int(kwargs.get("n_id", 1000)),
        n_hard=int(kwargs.get("n_hard", 1000)),
        n_extreme=int(kwargs.get("n_extreme", 500)),
        seed=int(kwargs.get("data_seed", 3000)),
        num_workers=int(kwargs.get("num_workers", 0)),
        force_rebuild=bool(kwargs.get("force_rebuild", False)),
    )

    def train_iter_fn(bsz: int = batch_size, seed: int = 3000) -> Iterator[Dict[str, Any]]:
        return sudoku_task.sudoku_train_iterator(
            dataset["train"], batch_size=bsz, seed=seed, augment=True
        )

    def val_eval_fn(model: torch.nn.Module, device: torch.device, **ev_kw: Any) -> Dict[str, Any]:
        return sudoku_task.evaluate_sudoku_val(
            model,
            dataset,
            device,
            num_loops=ev_kw.get("num_loops", 16),
            batch_size=ev_kw.get("batch_size", batch_size),
        )

    def eval_fn(model: torch.nn.Module, device: torch.device, **ev_kw: Any) -> Dict[str, Any]:
        return sudoku_task.evaluate_sudoku_full(
            model,
            dataset,
            device,
            batch_size=ev_kw.get("batch_size", batch_size),
            is_fixed_depth=ev_kw.get("is_fixed_depth", False),
        )

    def a3_data_fn(num_instances: int = 256) -> Dict[str, Any]:
        n_id = min(num_instances, int(dataset["test_id"]["puzzles"].shape[0]))
        n_ood = min(num_instances, int(dataset["ood_hard"]["puzzles"].shape[0]))
        id_batch = sudoku_task.pack_sudoku_batch(
            dataset["test_id"]["puzzles"][:n_id].numpy(),
            dataset["test_id"]["solutions"][:n_id].numpy(),
        )
        ood_batch = sudoku_task.pack_sudoku_batch(
            dataset["ood_hard"]["puzzles"][:n_ood].numpy(),
            dataset["ood_hard"]["solutions"][:n_ood].numpy(),
        )

        def score_fn(logits: torch.Tensor, batch: Dict[str, Any]) -> float:
            if logits.shape[-1] == 10:
                preds = logits[..., 1:10].argmax(dim=-1) + 1
            else:
                preds = logits[..., : sudoku_task.OUT_CLASSES].argmax(dim=-1) + 1
            sol = batch["solution_digits"].to(preds.device)
            return float((preds == sol).all(dim=-1).float().mean().item())

        return {"id_batch": id_batch, "ood_batch": ood_batch, "score_fn": score_fn, "causal": False}

    return TaskBundle(
        name="b2a_sudoku",
        vocab_size=sudoku_task.VOCAB_SIZE,
        out_classes=sudoku_task.OUT_CLASSES,
        aux_classes=0,
        causal=False,
        feature_dims=list(sudoku_task.FEATURE_DIMS),
        num_edge_types=0,
        max_seq_len=sudoku_task.SEQ_LEN,
        default_t_min=12,
        default_t_max=20,
        default_steps=4000,
        head_type="sudoku",
        train_iter_fn=train_iter_fn,
        val_eval_fn=val_eval_fn,
        eval_fn=eval_fn,
        a3_data_fn=a3_data_fn,
        meta=dict(dataset["meta"]),
    )



def build_task(name: str, data_dir: str | Path = "./data", **kwargs: Any) -> TaskBundle:
    key = TASK_ALIASES.get(name.lower(), name.lower())
    if key == "b1_s5":
        return _build_group_bundle("s5", curriculum=False, **kwargs)
    if key == "b1_s5_curr":
        return _build_group_bundle("s5", curriculum=True, **kwargs)
    if key == "b2a_sudoku":
        return _build_sudoku_bundle(data_dir, **kwargs)
    raise ValueError(f"Unknown task: {name!r}. Supported: {list_tasks()}")
