#!/usr/bin/env python3
"""Single-run trainer & full deep-rollout evaluator for exp16b_arch_truth.

Matches exp15c_arch_ablate/run_exp15c.py identically on datasets, seeds, curriculum,
deep-supervision loss, EMA selection, evaluation splits, norm ratios, and NaN guarding.
Adds transparent optimizer-group logging and explicitly places scoRNN skew_vec into
the regular matrix_decay AdamW group (not phys_no_decay).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

EXP_DIR = Path(__file__).resolve().parent
LAB_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("RECURRENCE_DATA_DIR", str(Path(__file__).resolve().parent / "data")))

for p in (EXP_DIR, LAB_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

from plasma_models.protocol import audit_zero_ln, count_core_params, count_total_params
from tasks import build_task, s5_task, sudoku_task
import train_eval as te
from models_exp16b import MODEL_SPECS_16B, build_model_exp16b

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _safe_float(x: Any) -> Optional[float]:
    if x is None or not math.isfinite(float(x)):
        return None
    return round(float(x), 6)


def build_exp16b_optimizer(
    model: nn.Module,
    lr_max: float,
    weight_decay: float,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> Tuple[torch.optim.AdamW, Dict[str, Any]]:
    """Build AdamW matching train_eval.build_adamw_optimizer, except scoRNN skew_vec goes to matrix_decay."""
    matrix_decay_params: List[nn.Parameter] = []
    embed_no_decay_params: List[nn.Parameter] = []
    phys_no_decay_params: List[nn.Parameter] = []
    skew_vec_group: Optional[str] = None
    skew_vec_names: List[str] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if "skew_vec" in lname:
            matrix_decay_params.append(param)
            skew_vec_group = "matrix_decay"
            skew_vec_names.append(name)
            continue
        is_phys_or_1d = (
            param.ndim < 2
            or any(kw in lname for kw in te.PHYS_PARAM_KEYWORDS)
            or "norm" in lname
            or lname.endswith(".bias")
            or lname == "bias"
        )
        if is_phys_or_1d:
            phys_no_decay_params.append(param)
        elif any(kw in lname for kw in te.EMBED_NO_WD_KEYWORDS):
            embed_no_decay_params.append(param)
        else:
            matrix_decay_params.append(param)

    groups: List[Dict[str, Any]] = []
    if matrix_decay_params:
        groups.append({
            "name": "matrix_decay", "params": matrix_decay_params,
            "lr": float(lr_max), "lr_max": float(lr_max), "weight_decay": float(weight_decay),
        })
    if embed_no_decay_params:
        groups.append({
            "name": "embed_no_decay", "params": embed_no_decay_params,
            "lr": float(lr_max), "lr_max": float(lr_max), "weight_decay": 0.0,
        })
    if phys_no_decay_params:
        groups.append({
            "name": "phys_no_decay", "params": phys_no_decay_params,
            "lr": float(lr_max), "lr_max": float(lr_max), "weight_decay": 0.0,
        })
    opt = torch.optim.AdamW(groups, lr=float(lr_max), betas=betas, eps=eps)
    summary = {
        "optimizer": "AdamW",
        "betas": list(betas),
        "eps": eps,
        "skew_vec_group": skew_vec_group,
        "skew_vec_params": skew_vec_names,
        "groups": [
            {
                "name": g["name"],
                "num_tensors": len(g["params"]),
                "num_elements": sum(int(p.numel()) for p in g["params"]),
                "lr_max": g["lr_max"],
                "weight_decay": g["weight_decay"],
            }
            for g in groups
        ],
    }
    return opt, summary


@torch.inference_mode()
def collect_model_diagnostics(model: nn.Module) -> Dict[str, Any]:
    raw_blk = getattr(model.loop_block, "_orig_mod", model.loop_block)
    diag: Dict[str, Any] = {}
    alphas = {}
    s_vals = {}
    for nm, p in model.named_parameters():
        cnm = te._clean_param_key(nm)
        if cnm.endswith(".alpha"):
            alphas[cnm] = _safe_float(p.detach().float().mean().item())
        elif cnm.endswith(".s"):
            s_vals[cnm] = _safe_float(p.detach().float().mean().item())
    if alphas:
        diag["learned_alpha"] = alphas
    if s_vals:
        diag["learned_s"] = s_vals
    if hasattr(raw_blk, "causal_conv_g") and raw_blk.causal_conv_g is not None:
        g = raw_blk.causal_conv_g.detach().float()
        diag["causal_conv_g_mean_abs"] = _safe_float(g.abs().mean().item())
    if hasattr(raw_blk, "orth_attn") and hasattr(raw_blk, "orth_ffn"):
        skew_info = {}
        for key in ("orth_attn", "orth_ffn"):
            mod = getattr(raw_blk, key)
            W = mod.build_matrix(torch.float32)
            eye = torch.eye(W.shape[0], device=W.device, dtype=torch.float32)
            orth_err = float((W.T @ W - eye).abs().max().item())
            sign, _ = torch.linalg.slogdet(W)
            sv = mod.skew_vec.detach().float()
            skew_info[key] = {
                "skew_vec_l2": _safe_float(torch.linalg.vector_norm(sv).item()),
                "skew_vec_max_abs": _safe_float(sv.abs().max().item()),
                "orth_err_max": _safe_float(orth_err),
                "det_sign": float(sign.item()),
                "n_neg_D": int(mod.n_neg),
            }
        diag["scornn_orth"] = skew_info
    return diag


def make_padded_s5_iter(
    batch_size: int,
    seed: int,
    total_steps: int,
    forbidden_hashes: Optional[Dict[int, Set[bytes]]] = None,
    max_len: int = 16,
):
    mul_table = s5_task.S5_MUL
    order = 120
    max_pos = s5_task.MAX_POS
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
        raw_tok = rng.integers(0, order, size=(batch_size, length), dtype=np.int64)
        if forbidden_hashes and length in forbidden_hashes:
            bad = forbidden_hashes[length]
            tok_u8 = np.ascontiguousarray(raw_tok, dtype=np.uint8)
            for idx in range(batch_size):
                while tok_u8[idx].tobytes() in bad:
                    new_row = rng.integers(0, order, size=(length,), dtype=np.int64)
                    raw_tok[idx] = new_row
                    tok_u8[idx] = new_row.astype(np.uint8)
        raw_tgt = s5_task.compute_prefix_products(raw_tok, mul_table)
        offsets = rng.integers(0, max_pos - max_len + 1, size=(batch_size, 1), dtype=np.int64)
        pos_ids = offsets + np.arange(max_len, dtype=np.int64)[None, :]

        tok_pad = np.zeros((batch_size, max_len), dtype=np.int64)
        tgt_pad = np.full((batch_size, max_len), -100, dtype=np.int64)
        tok_pad[:, :length] = raw_tok
        tgt_pad[:, :length] = raw_tgt
        yield {
            "tokens": torch.from_numpy(tok_pad),
            "targets": torch.from_numpy(tgt_pad),
            "pos_ids": torch.from_numpy(pos_ids),
            "length": length,
        }


def compute_s5_loss(model: nn.Module, batch: Dict[str, Any], num_loops: int) -> torch.Tensor:
    tokens = batch["tokens"].to(DEVICE)
    pos_ids = batch["pos_ids"].to(DEVICE)
    targets = batch["targets"].to(DEVICE)
    with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
        out = model(
            tokens, num_loops=num_loops, pos_ids=pos_ids, causal=True,
            return_all_logits=True, return_trajectory=False,
        )
    steps_w = te._deep_sup_steps_and_weights(out, use_deep_sup=True)
    total = torch.zeros((), device=DEVICE, dtype=torch.float32)
    for sl, w in steps_w:
        total = total + w * F.cross_entropy(sl[..., :120].float().reshape(-1, 120), targets.reshape(-1), ignore_index=-100)
    return total


@torch.inference_mode()
def eval_sudoku_full(model: nn.Module, dataset: Dict[str, Any], max_puzzles: int = 500) -> Dict[str, Any]:
    model.eval()
    loops_list = (16, 64, 128, 256)
    grid: Dict[str, Dict[str, Any]] = {}
    nan_stats: Dict[str, float] = {}

    with te.uncompiled_loop_block(model), torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
        for split_name in ("test_id", "ood_hard", "ood_extreme"):
            sp = dataset[split_name]
            n = min(max_puzzles, int(sp["puzzles"].shape[0]))
            puz_np = sp["puzzles"][:n].numpy().astype(np.int64)
            sol_np = sp["solutions"][:n].numpy().astype(np.int64)
            for T in loops_list:
                em_cnt = 0.0
                valid_cnt = 0.0
                blank_ok = 0.0
                blank_tot = 0.0
                cell_ok = 0.0
                cell_tot = 0.0
                nan_puz = 0.0
                for start in range(0, n, 256):
                    end = min(start + 256, n)
                    batch = sudoku_task.pack_sudoku_batch(puz_np[start:end], sol_np[start:end])
                    inp = sudoku_task._model_input_for_sudoku(model, batch, DEVICE)
                    pos = batch["pos_ids"].to(DEVICE)
                    out = model(inp, num_loops=T, pos_ids=pos, causal=False)
                    logits = out.logits
                    finite_mask = torch.isfinite(logits).all(dim=(1, 2))
                    nan_puz += float((~finite_mask).sum().item())
                    pred_raw = logits[..., :9].argmax(dim=-1).cpu().numpy() + 1
                    fm_np = finite_mask.cpu().numpy()
                    pred = np.where(fm_np[:, None], pred_raw, 0)
                    sol_s = sol_np[start:end]
                    puz_s = puz_np[start:end]
                    matches = (pred == sol_s)
                    em_cnt += float(np.all(matches, axis=1).sum())
                    valid_cnt += float(sudoku_task.check_sudoku_valid_batch(pred, puz_s).sum())
                    cell_ok += float(matches.sum())
                    cell_tot += float(matches.size)
                    bm = (puz_s == 0)
                    blank_ok += float((matches & bm).sum())
                    blank_tot += float(bm.sum())
                grid[f"{split_name}_T{T}"] = {
                    "board_em": round(em_cnt / n, 4),
                    "valid_rate": round(valid_cnt / n, 4),
                    "blank_acc": round(blank_ok / max(blank_tot, 1.0), 4),
                    "cell_acc": round(cell_ok / max(cell_tot, 1.0), 4),
                    "nan_frac": round(nan_puz / n, 4),
                }
                if T == 256:
                    nan_stats[f"{split_name}_nan_frac_T256"] = round(nan_puz / n, 4)

        sp_id = dataset["test_id"]
        nb = min(128, int(sp_id["puzzles"].shape[0]))
        batch_b = sudoku_task.pack_sudoku_batch(sp_id["puzzles"][:nb].numpy(), sp_id["solutions"][:nb].numpy())
        inp_b = sudoku_task._model_input_for_sudoku(model, batch_b, DEVICE)
        pos_b = batch_b["pos_ids"].to(DEVICE)
        out_tr = model(inp_b, num_loops=256, pos_ids=pos_b, causal=False, return_trajectory=True)
        traj = out_tr.trajectory.float()
        norms: Dict[str, Optional[float]] = {}
        for T in (1, 16, 64, 128, 256):
            ht = traj[T]
            if not torch.isfinite(ht).all():
                norms[f"h{T}"] = None
            else:
                norms[f"h{T}"] = float(torch.linalg.vector_norm(ht, dim=-1).mean().item())
        h16 = norms["h16"]

        def _rat(t_key: str) -> Optional[float]:
            v = norms[t_key]
            if v is None or h16 is None or h16 <= 1e-12:
                return None
            return round(v / h16, 5)

    return {
        "grid": grid,
        "norms": {k: _safe_float(v) if v is not None else None for k, v in norms.items()},
        "norm_ratio_64_16": _rat("h64"),
        "norm_ratio_128_16": _rat("h128"),
        "norm_ratio_256_16": _rat("h256"),
        "nan_stats": nan_stats,
        "any_nan_T256": any(v > 0 for v in nan_stats.values()) or (norms["h256"] is None),
    }


@torch.inference_mode()
def eval_s5_full(model: nn.Module, eval_sets: Dict[int, Dict[str, torch.Tensor]]) -> Dict[str, Any]:
    model.eval()
    pairs = [
        ("ID_L16_T16", 16, 16), ("ID_L16_T32", 16, 32), ("ID_L16_T64", 16, 64),
        ("OOD_L24_T64", 24, 64),
        ("OOD_L32_T64", 32, 64), ("OOD_L32_T128", 32, 128),
        ("OOD_L48_T64", 48, 64), ("OOD_L48_T128", 48, 128),
    ]
    grid: Dict[str, Dict[str, Any]] = {}
    nan_stats: Dict[str, float] = {}

    with te.uncompiled_loop_block(model), torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
        for label, L, T in pairs:
            ds = eval_sets[L]
            n = int(ds["tokens"].shape[0])
            corr_all = 0.0
            tot_all = 0.0
            corr_fin = 0.0
            seq_em = 0.0
            nan_cnt = 0.0
            for start in range(0, n, 256):
                end = min(start + 256, n)
                tok = ds["tokens"][start:end].to(DEVICE)
                pos = ds["pos_ids"][start:end].to(DEVICE)
                tgt = ds["targets"][start:end].to(DEVICE)
                out = model(tok, num_loops=T, pos_ids=pos, causal=True)
                logits = out.logits[..., :120]
                fin = torch.isfinite(logits).all(dim=(1, 2))
                nan_cnt += float((~fin).sum().item())
                pred = logits.argmax(dim=-1)
                pred = torch.where(fin[:, None], pred, torch.full_like(pred, -1))
                m = (pred == tgt)
                corr_all += float(m.sum().item())
                tot_all += float(m.numel())
                corr_fin += float(m[:, -1].sum().item())
                seq_em += float(m.all(dim=1).sum().item())
            grid[label] = {
                "acc_all": round(corr_all / max(tot_all, 1.0), 4),
                "acc_final": round(corr_fin / max(n, 1), 4),
                "seq_em": round(seq_em / max(n, 1), 4),
                "nan_frac": round(nan_cnt / max(n, 1), 4),
            }
            if T == 128:
                nan_stats[f"{label}_nan_frac"] = round(nan_cnt / max(n, 1), 4)

        ds48 = eval_sets[48]
        nb = min(128, int(ds48["tokens"].shape[0]))
        out_tr = model(
            ds48["tokens"][:nb].to(DEVICE), num_loops=128,
            pos_ids=ds48["pos_ids"][:nb].to(DEVICE), causal=True, return_trajectory=True,
        )
        traj = out_tr.trajectory.float()
        norms: Dict[str, Optional[float]] = {}
        for T in (1, 16, 64, 128):
            ht = traj[T]
            if not torch.isfinite(ht).all():
                norms[f"h{T}"] = None
            else:
                norms[f"h{T}"] = float(torch.linalg.vector_norm(ht, dim=-1).mean().item())
        h16 = norms["h16"]

        def _rat(t_key: str) -> Optional[float]:
            v = norms[t_key]
            if v is None or h16 is None or h16 <= 1e-12:
                return None
            return round(v / h16, 5)

    return {
        "grid": grid,
        "norms": {k: _safe_float(v) if v is not None else None for k, v in norms.items()},
        "norm_ratio_64_16": _rat("h64"),
        "norm_ratio_128_16": _rat("h128"),
        "nan_stats": nan_stats,
        "any_nan_T128": any(v > 0 for v in nan_stats.values()) or (norms["h128"] is None),
    }


def run_single_sudoku(
    name: str, seed: int, steps: int, batch_size: int, lr: float,
    wd: float, ema_decay: float, use_compile: bool, out_path: Path, max_eval: int = 500,
) -> Dict[str, Any]:
    task = build_task("b2a_sudoku", data_dir=DATA_DIR, batch_size=batch_size)
    dataset = torch.load(DATA_DIR / "b2a_sudoku.pt", map_location="cpu", weights_only=False)
    te.seed_everything(seed)
    kw = dict(
        vocab_size=task.vocab_size, out_classes=task.out_classes,
        aux_classes=0, num_edge_types=0, max_seq_len=task.max_seq_len, use_rope=True,
    )
    model = build_model_exp16b(name, kw).to(DEVICE)
    p_core = count_core_params(model)
    p_total = count_total_params(model)
    aud = audit_zero_ln(model)
    zln_ok = bool(aud.passed and aud.declared_zero_ln)
    if name != "b1_conv_rmsnorm":
        assert zln_ok, f"Sudoku {name} failed Zero-LN audit: {aud.to_dict()}"

    if use_compile:
        model.enable_block_compile(dynamic=False)

    opt, opt_summary = build_exp16b_optimizer(model, lr_max=lr, weight_decay=wd)
    ema = te.ModelEMA(model, decay=ema_decay)
    ce_loss_fn = te.make_ce_loss_fn("ce")
    train_iter = task.train_iter_fn(bsz=batch_size, seed=seed + 1000)
    rng = np.random.default_rng(seed + 555)

    t0 = time.perf_counter()
    model.train()
    loss_ema = 0.0
    nan_streak = 0
    diverged = False
    nan_step: Optional[int] = None
    curve = []
    for step in range(1, steps + 1):
        batch = next(train_iter)
        te.step_optimizer_lrs(opt, step - 1, steps, lr)
        t_cur = int(rng.integers(12, 21))
        opt.zero_grad(set_to_none=True)
        loss, _ = te.compute_training_step_loss(model, task, batch, t_cur, ce_loss_fn, DEVICE, use_bf16=True)
        lv = float(loss.detach().item())
        if not math.isfinite(lv):
            nan_streak += 1
            if nan_streak >= 3:
                diverged = True
                nan_step = step
                break
            continue
        nan_streak = 0
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            nan_streak += 1
            if nan_streak >= 3:
                diverged = True
                nan_step = step
                break
            continue
        opt.step()
        ema.update(model)
        loss_ema = lv if step == 1 else (0.95 * loss_ema + 0.05 * lv)
        if step % max(1, steps // 10) == 0 or step == steps:
            curve.append({"step": step, "loss_ema": round(loss_ema, 4)})
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0

    use_ema = False
    diag: Dict[str, Any] = {}
    if not diverged:
        sub_val = {"puzzles": dataset["test_id"]["puzzles"][:250], "solutions": dataset["test_id"]["solutions"][:250]}
        with te.uncompiled_loop_block(model), torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
            rv = sudoku_task.evaluate_sudoku_split(model, sub_val, 16, DEVICE, batch_size=256)
        with ema.apply(model), te.uncompiled_loop_block(model), torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
            ev_v = sudoku_task.evaluate_sudoku_split(model, sub_val, 16, DEVICE, batch_size=256)
        use_ema = (ev_v['board_em'], ev_v["blank_acc"]) > (rv['board_em'], rv["blank_acc"])
        if use_ema:
            with ema.apply(model):
                ev = eval_sudoku_full(model, dataset, max_puzzles=max_eval)
                diag = collect_model_diagnostics(model)
        else:
            ev = eval_sudoku_full(model, dataset, max_puzzles=max_eval)
            diag = collect_model_diagnostics(model)
    else:
        ev = {
            "grid": {}, "norms": {}, "norm_ratio_64_16": None, "norm_ratio_128_16": None,
            "norm_ratio_256_16": None, "nan_stats": {}, "any_nan_T256": True,
        }

    res = {
        "task": "sudoku", "name": name, "tier": "1M", "seed": seed,
        "p_core": p_core, "p_total": p_total, "zero_ln_passed": zln_ok,
        "steps": steps, "batch_size": batch_size, "lr": lr, "wd": wd, "ema_decay": ema_decay,
        "optimizer_config": opt_summary,
        "compile": use_compile, "train_wall_s": round(train_s, 2),
        "selected_weights": "ema" if use_ema else "raw",
        "final_loss_ema": _safe_float(loss_ema) if not diverged else None,
        "diverged": diverged, "nan_step": nan_step,
        "curve": curve, "diagnostics": diag, "eval": ev,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    g16 = ev.get("grid", {}).get("test_id_T16", {})
    g256 = ev.get("grid", {}).get("test_id_T256", {})
    gh = ev.get("grid", {}).get("ood_hard_T256", {})
    print(
        f"DONE sudoku {name} s{seed} lr={lr} | p_core={p_core} wall={train_s:.1f}s "
        f"div={diverged} loss={res['final_loss_ema']} | "
        f"ID16={g16.get('board_em')} ID256={g256.get('board_em')} Hard256={gh.get('board_em')} "
        f"nr256={ev.get('norm_ratio_256_16')} nan256={ev.get('any_nan_T256')}",
        flush=True,
    )
    return res


def run_single_s5(
    name: str, seed: int, steps: int, batch_size: int, lr: float,
    wd: float, ema_decay: float, use_compile: bool, out_path: Path, eval_samples: int = 1000,
) -> Dict[str, Any]:
    eval_sets = s5_task.build_fixed_group_eval_sets(group="s5", num_samples=eval_samples)
    forbidden = s5_task.build_forbidden_hash_map(eval_sets)

    te.seed_everything(seed)
    kw = dict(
        vocab_size=120, out_classes=120,
        aux_classes=0, num_edge_types=0, max_seq_len=512, use_rope=True,
    )
    model = build_model_exp16b(name, kw).to(DEVICE)
    p_core = count_core_params(model)
    p_total = count_total_params(model)
    aud = audit_zero_ln(model)
    zln_ok = bool(aud.passed and aud.declared_zero_ln)
    if name != "b1_conv_rmsnorm":
        assert zln_ok, f"S5 {name} failed Zero-LN audit: {aud.to_dict()}"

    if use_compile:
        model.enable_block_compile(dynamic=False)

    opt, opt_summary = build_exp16b_optimizer(model, lr_max=lr, weight_decay=wd)
    ema = te.ModelEMA(model, decay=ema_decay)
    train_iter = make_padded_s5_iter(
        batch_size=batch_size, seed=seed + 2000, total_steps=steps,
        forbidden_hashes=forbidden, max_len=16,
    )
    rng = np.random.default_rng(seed + 555)

    t0 = time.perf_counter()
    model.train()
    loss_ema = 0.0
    nan_streak = 0
    diverged = False
    nan_step: Optional[int] = None
    curve = []
    for step in range(1, steps + 1):
        batch = next(train_iter)
        te.step_optimizer_lrs(opt, step - 1, steps, lr)
        t_cur = int(rng.integers(10, 17))
        opt.zero_grad(set_to_none=True)
        loss = compute_s5_loss(model, batch, t_cur)
        lv = float(loss.detach().item())
        if not math.isfinite(lv):
            nan_streak += 1
            if nan_streak >= 3:
                diverged = True
                nan_step = step
                break
            continue
        nan_streak = 0
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            nan_streak += 1
            if nan_streak >= 3:
                diverged = True
                nan_step = step
                break
            continue
        opt.step()
        ema.update(model)
        loss_ema = lv if step == 1 else (0.95 * loss_ema + 0.05 * lv)
        if step % max(1, steps // 10) == 0 or step == steps:
            curve.append({"step": step, "loss_ema": round(loss_ema, 4)})
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0

    use_ema = False
    diag: Dict[str, Any] = {}
    if not diverged:
        with te.uncompiled_loop_block(model), torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
            rv = s5_task.evaluate_group_length_loops(model, eval_sets[16], 16, DEVICE, batch_size=256, group_order=120)
        with ema.apply(model), te.uncompiled_loop_block(model), torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16):
            ev_v = s5_task.evaluate_group_length_loops(model, eval_sets[16], 16, DEVICE, batch_size=256, group_order=120)
        use_ema = (ev_v["acc_final"], ev_v['acc_all']) > (rv["acc_final"], rv['acc_all'])
        if use_ema:
            with ema.apply(model):
                ev = eval_s5_full(model, eval_sets)
                diag = collect_model_diagnostics(model)
        else:
            ev = eval_s5_full(model, eval_sets)
            diag = collect_model_diagnostics(model)
    else:
        ev = {
            "grid": {}, "norms": {}, "norm_ratio_64_16": None,
            "norm_ratio_128_16": None, "nan_stats": {}, "any_nan_T128": True,
        }

    res = {
        "task": "s5", "name": name, "tier": "1M", "seed": seed,
        "p_core": p_core, "p_total": p_total, "zero_ln_passed": zln_ok,
        "steps": steps, "batch_size": batch_size, "lr": lr, "wd": wd, "ema_decay": ema_decay,
        "optimizer_config": opt_summary,
        "compile": use_compile, "train_wall_s": round(train_s, 2),
        "selected_weights": "ema" if use_ema else "raw",
        "final_loss_ema": _safe_float(loss_ema) if not diverged else None,
        "diverged": diverged, "nan_step": nan_step,
        "curve": curve, "diagnostics": diag, "eval": ev,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    g16 = ev.get("grid", {}).get("ID_L16_T16", {})
    g64 = ev.get("grid", {}).get("ID_L16_T64", {})
    g32 = ev.get("grid", {}).get("OOD_L32_T128", {})
    print(
        f"DONE s5({steps}) {name} s{seed} lr={lr} | p_core={p_core} wall={train_s:.1f}s "
        f"div={diverged} loss={res['final_loss_ema']} | "
        f"L16T16={g16.get('acc_all')} L16T64={g64.get('acc_all')} L32T128={g32.get('acc_all')} "
        f"nr128={ev.get('norm_ratio_128_16')} nan128={ev.get('any_nan_T128')}",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=("sudoku", "s5"), required=True)
    ap.add_argument("--model", choices=tuple(MODEL_SPECS_16B.keys()), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--lr", type=float, default=0.0024)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--max-eval", type=int, default=500)
    ap.add_argument("--s5-eval-samples", type=int, default=1000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    if args.task == "sudoku":
        run_single_sudoku(
            args.model, args.seed, args.steps, args.batch_size, args.lr,
            args.wd, args.ema, not args.no_compile, out_path, max_eval=args.max_eval,
        )
    else:
        run_single_s5(
            args.model, args.seed, args.steps, args.batch_size, args.lr,
            args.wd, args.ema, not args.no_compile, out_path, eval_samples=args.s5_eval_samples,
        )


if __name__ == "__main__":
    main()
