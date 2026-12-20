#!/usr/bin/env python3
"""cand3_conformer_opt.py: Candidate 3 — Iterative Zero-LN 3D Molecular Conformer Optimizer.

Task:
  Given an unrelaxed 3D molecular conformer R^(0) (500 K DFT snapshot OR harder R_dft + 0.25 A noise)
  and atomic numbers z (ZERO force-field inputs, ZERO MMFF energies/forces, ZERO Layer-0 prior),
  iteratively relax R^(0) -> R^(1) -> ... -> R^(T) via weight-tied SE(3)-equivariant updates
  trained at T_train = 16 and unrolled out-of-distribution to T_eval in {16, 32, 64, 128, 256}.

Evaluation:
  ALL predicted conformers R^(T) are evaluated externally under the EXACT RDKit MMFF94s Hamiltonian
  via prep_cand3_mmff.py --eval-npz (using RDKIT_PYTHON, .venv_tools if present, or sys.executable; zero learned-oracle circularity!).

Models (6 total; all 5 neural optimizers matched ~40.1K params within +/-1.5%):
  - opt_cayley_elsasser : Pure Zero-LN Cayley SU(2) + Elsasser + SwiGLU (NO Cl(1,2))
  - opt_b1_rmsnorm      : Fair Pre-RMSNorm Looped Transformer (active final_norm=RMSNorm)
  - opt_dyt             : Fair Zero-LN DynamicTanh Looped Transformer (active final_norm=DyT)
  - opt_derf            : Fair Zero-LN Derf Looped Transformer (active final_norm=Derf)
  - opt_egnn_looped     : Weight-tied SE(3)-equivariant Looped EGNN coordinate updater
  - rdkit_mmff94s       : External exact RDKit MMFF94s minimizer baseline
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import common_models as cm

CAND3_NEURAL_MODELS: List[str] = [
    "opt_cayley_elsasser",
    "opt_b1_rmsnorm",
    "opt_dyt",
    "opt_derf",
    "opt_egnn_looped",
]

CAND3_MODELS: List[str] = CAND3_NEURAL_MODELS + ["rdkit_mmff94s"]

CAND3_ZEROLN_MODELS: Tuple[str, ...] = (
    "opt_cayley_elsasser",
    "opt_dyt",
    "opt_derf",
    "opt_egnn_looped",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_cand3"
OUT_DIR = BASE_DIR / "results_cand3"
_DEFAULT_VENV_PY = BASE_DIR / ".venv_tools" / "bin" / "python3"
_RDKIT_ENV_PY = os.environ.get("RDKIT_PYTHON", "").strip()
VENV_TOOLS_PY = Path(
    _RDKIT_ENV_PY
    if _RDKIT_ENV_PY
    else (str(_DEFAULT_VENV_PY) if _DEFAULT_VENV_PY.exists() else sys.executable)
)
PREP_SCRIPT = BASE_DIR / "prep_cand3_mmff.py"


# ==============================================================================
# 1. Iterative SE(3)-Equivariant 3D Conformer Optimizer
# ==============================================================================

class IterativeConformerOptimizer(nn.Module):
    """Weight-tied iterative SE(3)-equivariant 3D conformer optimizer."""

    def __init__(
        self,
        arch: str,
        r_cut: float,
        max_step: float = 0.25,
    ) -> None:
        super().__init__()
        if arch not in CAND3_NEURAL_MODELS:
            raise ValueError(f"Unknown Candidate 3 neural arch={arch}")
        self.arch = arch
        self.r_cut = float(r_cut)
        self.max_step = float(max_step)

        self.encoder: Optional[cm.MolGeometryEncoder] = None
        self.loop_block: Optional[nn.Module] = None
        self.disp_head: Optional[cm.SE3PairVectorHead] = None
        self.egnn_opt: Optional[cm.LoopedEGNNOpt] = None

        if arch == "opt_egnn_looped":
            self.egnn_opt = cm.LoopedEGNNOpt(
                r_cut=r_cut, d_h=64, d_msg=62, n_heads=4, n_rbf=16, max_step=max_step, res_scale=0.25
            )
        else:
            d = 64
            H = 4
            self.encoder = cm.MolGeometryEncoder(d_model=d, n_heads=H, r_cut=r_cut, n_rbf=16)
            if arch == "opt_cayley_elsasser":
                self.loop_block = cm.CayleyElsasserMolBlock(d_model=d, n_heads=H, h_ff=20)
            elif arch == "opt_b1_rmsnorm":
                self.loop_block = cm.B1RMSNormMolBlock(d_model=d, n_heads=H, d_ff=46, res_scale=0.25)
            elif arch == "opt_dyt":
                self.loop_block = cm.DyTMolBlock(d_model=d, n_heads=H, d_ff=46, res_scale=0.25)
            elif arch == "opt_derf":
                self.loop_block = cm.DerfMolBlock(d_model=d, n_heads=H, d_ff=46, res_scale=0.25)
            self.disp_head = cm.SE3PairVectorHead(d_model=d, n_rbf=16, d_pair=24, max_mag=max_step)

    def init_state(self, R0: Tensor, z_idx: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        if self.egnn_opt is not None:
            return self.egnn_opt.init_state(R0, z_idx), None
        assert self.encoder is not None
        x0, _, _, _, _, _, _ = self.encoder(R0, z_idx)
        if isinstance(self.loop_block, cm.CayleyElsasserMolBlock):
            I0 = self.loop_block.precompute_I0(x0[..., : self.loop_block.d_half])
            return x0, I0
        return x0, None

    def step(
        self,
        R: Tensor,
        z_idx: Tensor,
        state: Tuple[Tensor, Optional[Tensor]],
    ) -> Tuple[Tensor, Tuple[Tensor, Optional[Tensor]]]:
        """Perform 1 weight-tied SE(3)-equivariant optimization step R -> R + dR."""
        h_prev, I0 = state
        if self.egnn_opt is not None:
            R_next, h_next = self.egnn_opt.step(R, h_prev, z_idx)
            return R_next, (h_next, None)

        assert self.encoder is not None and self.loop_block is not None and self.disp_head is not None
        x_t, edge_bias, rbf, _, f_cut, u_ij, eye = self.encoder(R, z_idx)

        if isinstance(self.loop_block, cm.CayleyElsasserMolBlock):
            assert I0 is not None
            ext_fields = self.loop_block.project_coil(x_t)
            h_next = self.loop_block(h_prev, ext_fields, I0, edge_bias, f_cut, eye)
            h_read = h_next
        else:
            assert isinstance(self.loop_block, cm._NormedTransformerMolBlock)
            u_proj = self.loop_block.project_input(x_t)
            h_next = self.loop_block(h_prev, u_proj, edge_bias, f_cut, eye)
            h_read = self.loop_block.readout_state(h_next)  # Active final_norm!

        dR = self.disp_head(h_read, rbf, f_cut, u_ij)
        return R + dR, (h_next, I0)

    def unroll(
        self,
        R0: Tensor,
        z_idx: Tensor,
        n_steps: int,
        return_all_R: bool = False,
        record_horizons: Optional[Tuple[int, ...]] = None,
    ) -> Dict[str, Any]:
        """Unroll optimizer for n_steps iterations, optionally capturing snapshots at record_horizons."""
        R = R0
        state = self.init_state(R0, z_idx)
        R_list: Optional[List[Tensor]] = [] if return_all_R else None
        snaps: Dict[int, Tensor] = {}
        snaps_prev: Dict[int, Tensor] = {}
        norms: Dict[int, float] = {}
        R_step1: Optional[Tensor] = None
        h_set = set(record_horizons) if record_horizons is not None else set()

        for t in range(1, n_steps + 1):
            R_prev = R
            R, state = self.step(R, z_idx, state)
            if t == 1:
                R_step1 = R
            if R_list is not None:
                R_list.append(R)
            if t in h_set or t == 16:
                norms[t] = float(state[0].detach().float().norm(dim=-1).mean().item())
            if t in h_set:
                snaps[t] = R.detach()
                snaps_prev[t] = R_prev.detach()

        return {
            "R_final": R,
            "R_all": torch.stack(R_list, dim=1) if R_list is not None else None,
            "R_step1": R_step1,
            "snaps": snaps,
            "snaps_prev": snaps_prev,
            "norms": norms,
        }


# ==============================================================================
# 2. Dataset Loader & Loss Functions
# ==============================================================================

def load_cand3_npz(molecule: str, data_dir: Path = DATA_DIR) -> Dict[str, Any]:
    path = data_dir / f"{molecule}_mmff.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: {VENV_TOOLS_PY} {PREP_SCRIPT} --prep --molecules {molecule}"
        )
    d = np.load(path)
    z = d["z"].astype(np.int64)
    z_idx = np.array([cm.Z_TO_IDX[int(zi)] for zi in z], dtype=np.int64)
    r_cut = float(cm.DATASET_SPECS[molecule]["r_cut"])
    out: Dict[str, Any] = {
        "molecule": molecule,
        "A": len(z),
        "z": z,
        "z_idx": z_idx,
        "r_cut": r_cut,
        "masses": d["masses"].astype(np.float64),
        "bond_i": d["bond_i"].astype(np.int64),
        "bond_j": d["bond_j"].astype(np.int64),
        "bond_d0": d["bond_d0"].astype(np.float64),
    }
    for sp in ("train", "val", "test_dft", "test_noisy"):
        out[f"{sp}_R0"] = d[f"{sp}_R0"].astype(np.float64)
        out[f"{sp}_R_star"] = d[f"{sp}_R_star"].astype(np.float64)
        out[f"{sp}_E0_mmff"] = d[f"{sp}_E0_mmff"].astype(np.float64)
        out[f"{sp}_E_star_mmff"] = d[f"{sp}_E_star_mmff"].astype(np.float64)
        out[f"{sp}_time_ms"] = d[f"{sp}_time_ms"].astype(np.float64)
    return out


def _pairwise_dist(R: Tensor, eps: float = 1e-8) -> Tensor:
    B, A, _ = R.shape
    diff = R.unsqueeze(2) - R.unsqueeze(1)
    eye = torch.eye(A, device=R.device, dtype=R.dtype).unsqueeze(0)
    d = torch.sqrt((diff * diff).sum(dim=-1) + (eps * eps) + eye)
    return d * (1.0 - eye)


@torch.no_grad()
def _kabsch_align_batch_torch(P_c: Tensor, Q_c: Tensor) -> Tensor:
    """Rigidly align centroid-centered P_c onto Q_c ([B, A, 3]) via proper rotation (det=+1) in FP64."""
    P64 = P_c.detach().to(torch.float64)
    Q64 = Q_c.detach().to(torch.float64)
    H = torch.einsum("bai,baj->bij", P64, Q64)
    U, _, Vh = torch.linalg.svd(H)
    V = Vh.transpose(-1, -2)
    Ut = U.transpose(-1, -2)
    det = torch.linalg.det(torch.bmm(V, Ut))
    D = torch.eye(3, dtype=torch.float64, device=P_c.device).unsqueeze(0).repeat(P_c.shape[0], 1, 1)
    D[:, 2, 2] = torch.where(det < 0.0, -1.0, 1.0)
    R_opt = torch.bmm(torch.bmm(V, D), Ut)
    P_aligned = torch.einsum("bai,bji->baj", P64, R_opt)
    return P_aligned.to(P_c.dtype)


def _eval_val_geom(
    model: IterativeConformerOptimizer,
    data: Dict[str, Any],
    device: torch.device,
    t_eval: int = 16,
) -> Dict[str, float]:
    model.eval()
    z_idx = torch.tensor(data["z_idx"], dtype=torch.long, device=device)
    R0 = torch.tensor(data["val_R0"], dtype=torch.float32, device=device)
    R_star = torch.tensor(data["val_R_star"], dtype=torch.float32, device=device)
    with torch.no_grad():
        res = model.unroll(R0, z_idx, n_steps=t_eval, return_all_R=False, record_horizons=(t_eval,))
        R_hat = res["R_final"]
        R_prev = res["snaps_prev"][t_eval]
        D_hat = _pairwise_dist(R_hat)
        D_star = _pairwise_dist(R_star)
        dist_rmse = float(torch.sqrt(F.mse_loss(D_hat, D_star)).item())
        step_resid = float(torch.sqrt(((R_hat - R_prev) ** 2).sum(dim=-1).mean()).item())
    kab = cm.kabsch_rmsd_batch(R_hat.cpu().numpy(), data["val_R_star"])
    return {
        "val_kabsch_rmsd_A": round(float(kab.mean()), 5),
        "val_dist_rmse_A": round(dist_rmse, 5),
        "val_step_resid_A": round(step_resid, 6),
    }


# ==============================================================================
# 3. Training Loop (T_train = 16)
# ==============================================================================

def train_cand3_model(
    arch: str,
    data: Dict[str, Any],
    device: torch.device,
    seed: int = 42,
    lr: float = 1e-3,
    steps: int = 2000,
    batch_size: int = 32,
    t_train: int = 16,
    grad_clip: float = 1.0,
) -> Tuple[IterativeConformerOptimizer, Dict[str, Any]]:
    cm.seed_everything(seed)
    t0 = time.perf_counter()

    model = IterativeConformerOptimizer(arch=arch, r_cut=data["r_cut"], max_step=0.25).to(device)
    zero_ln_ok, found_norms = cm.audit_zero_ln(model)
    pcounts = cm.count_params(model)

    R0_tr = torch.tensor(data["train_R0"], dtype=torch.float32, device=device)
    Rs_tr = torch.tensor(data["train_R_star"], dtype=torch.float32, device=device)
    Ds_tr = _pairwise_dist(Rs_tr)
    z_idx = torch.tensor(data["z_idx"], dtype=torch.long, device=device)
    N_tr = len(R0_tr)

    # Quadratically increasing step weights emphasizing convergence near T_train
    w_raw = torch.tensor([(t / float(t_train)) ** 2 for t in range(1, t_train + 1)], dtype=torch.float32, device=device)
    w_t = w_raw / w_raw.sum()

    opt = torch.optim.AdamW(cm.make_adamw_param_groups(model, lr=lr, weight_decay=1e-4))
    warmup = max(1, min(100, steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    ema = cm.ModelEMA(model, decay=0.995)
    rng = np.random.default_rng(seed + 4000)
    nan_steps = 0
    n_skipped_nonfinite = 0
    loss_hist: List[float] = []

    model.train()
    for step in range(1, steps + 1):
        b_idx = rng.integers(0, N_tr, size=min(batch_size, N_tr))
        R0_b = R0_tr[b_idx]
        Rs_b = Rs_tr[b_idx]
        Ds_b = Ds_tr[b_idx]

        opt.zero_grad(set_to_none=True)
        out = model.unroll(R0_b, z_idx, n_steps=t_train, return_all_R=True)
        R_all = out["R_all"]  # [B, T_train, A, 3]
        assert R_all is not None

        loss_coord = torch.tensor(0.0, device=device)
        loss_dist = torch.tensor(0.0, device=device)
        Rs_c = Rs_b - Rs_b.mean(dim=1, keepdim=True)
        for ti in range(t_train):
            Rt = R_all[:, ti]
            wt = w_t[ti]
            Rt_c = Rt - Rt.mean(dim=1, keepdim=True)
            # Detached step-wise Kabsch alignment eliminates rotational frame penalty on large relaxations
            Rs_aligned = _kabsch_align_batch_torch(Rs_c, Rt_c)
            loss_coord = loss_coord + wt * F.mse_loss(Rt_c, Rs_aligned)
            loss_dist = loss_dist + wt * F.mse_loss(_pairwise_dist(Rt), Ds_b)

        # Fixed-point equilibrium smoothness at final step
        loss_fp = F.mse_loss(R_all[:, -1], R_all[:, -2])
        loss = loss_coord + 0.5 * loss_dist + 0.25 * loss_fp

        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            nan_steps += 1
            n_skipped_nonfinite += 1
            continue
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if not torch.isfinite(grad_norm):
            opt.zero_grad(set_to_none=True)
            n_skipped_nonfinite += 1
            continue
        opt.step()
        sched.step()
        ema.update(model)

        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            loss_hist.append(round(float(loss.item()), 5))

    # Select raw vs EMA strictly on validation split (ZERO test leakage!)
    val_raw = _eval_val_geom(model, data, device, t_eval=t_train)
    backup = ema.apply_to(model)
    val_ema = _eval_val_geom(model, data, device, t_eval=t_train)
    score_raw = val_raw["val_kabsch_rmsd_A"] + val_raw["val_dist_rmse_A"]
    score_ema = val_ema["val_kabsch_rmsd_A"] + val_ema["val_dist_rmse_A"]
    if score_ema <= score_raw:
        selected = "ema"
        val_best = val_ema
    else:
        ema.restore(model, backup)
        selected = "raw"
        val_best = val_raw

    train_sec = time.perf_counter() - t0
    return model, {
        "arch": arch,
        "seed": seed,
        "lr": lr,
        "steps": steps,
        "t_train": t_train,
        "params": pcounts,
        "zero_ln_ok": zero_ln_ok,
        "found_norms": found_norms,
        "nan_steps": nan_steps,
        "n_skipped_nonfinite": n_skipped_nonfinite,
        "val_raw": val_raw,
        "val_ema": val_ema,
        "val_best_kabsch_rmsd_A": val_best["val_kabsch_rmsd_A"],
        "val_best_dist_rmse_A": val_best["val_dist_rmse_A"],
        "val_best_step_resid_A": val_best["val_step_resid_A"],
        "selected_weights": selected,
        "loss_trace": loss_hist,
        "train_sec": round(train_sec, 3),
        "ms_per_train_step": round(1000.0 * train_sec / max(1, steps), 3),
    }


# ==============================================================================
# 4. Unroll T = 16, 32, 64, 128, 256 & External Exact RDKit MMFF94s Scoring
# ==============================================================================

def evaluate_cand3_external_mmff(
    model: IterativeConformerOptimizer,
    data: Dict[str, Any],
    device: torch.device,
    split: str,
    out_dir: Path,
    tag: str,
    horizons: Tuple[int, ...] = (16, 32, 64, 128, 256),
) -> Dict[str, Any]:
    """Unroll up to max(horizons) on GPU, save predicted geometries, and score via RDKit MMFF94s."""
    model.eval()
    z_idx = torch.tensor(data["z_idx"], dtype=torch.long, device=device)
    R0_np = data[f"{split}_R0"]
    N = len(R0_np)
    R0 = torch.tensor(R0_np, dtype=torch.float32, device=device)
    max_T = max(horizons)

    # Warmup 1 step for accurate CUDA timing
    with torch.no_grad():
        _ = model.unroll(R0[:2], z_idx, n_steps=2)
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Timed batched B=N (e.g. B=100) GPU throughput pass
    save_dict: Dict[str, Any] = {}
    R = R0
    state = model.init_state(R0, z_idx)
    norm_16: Optional[float] = None
    h_set = set(horizons)

    t_start = time.perf_counter()
    with torch.no_grad():
        for t in range(1, max_T + 1):
            R_prev = R
            R, state = model.step(R, z_idx, state)
            if t == 1:
                save_dict["R_step1"] = R.detach().cpu().numpy().astype(np.float64)
            if t == 16:
                norm_16 = float(state[0].detach().float().norm(dim=-1).mean().item())
            if t in h_set:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                norm_t = float(state[0].detach().float().norm(dim=-1).mean().item())
                n_ratio = (norm_t / max(1e-12, norm_16)) if norm_16 is not None else 1.0
                save_dict[f"R_hat_T{t}"] = R.detach().cpu().numpy().astype(np.float64)
                save_dict[f"R_hat_prev_T{t}"] = R_prev.detach().cpu().numpy().astype(np.float64)
                save_dict[f"norm_ratio_T{t}"] = np.array(n_ratio, dtype=np.float64)
                save_dict[f"ms_per_conf_T{t}"] = np.array(elapsed_ms / float(N), dtype=np.float64)
                save_dict[f"ms_per_conf_B100_T{t}"] = np.array(elapsed_ms / float(N), dtype=np.float64)

    # Timed unbatched B=1 latency pass (apples-to-apples vs B=1 CPU classical minimizers!)
    n_b1 = min(10, N)
    b1_ms_accum: Dict[int, float] = {h: 0.0 for h in horizons}
    with torch.no_grad():
        _ = model.unroll(R0[:1], z_idx, n_steps=2)
        if device.type == "cuda":
            torch.cuda.synchronize()
        for bi in range(n_b1):
            Rb1 = R0[bi : bi + 1]
            st1 = model.init_state(Rb1, z_idx)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tb1 = time.perf_counter()
            for t in range(1, max_T + 1):
                Rb1, st1 = model.step(Rb1, z_idx, st1)
                if t in h_set:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    b1_ms_accum[t] += (time.perf_counter() - tb1) * 1000.0
    for h in horizons:
        save_dict[f"ms_per_conf_B1_T{h}"] = np.array(b1_ms_accum[h] / float(max(1, n_b1)), dtype=np.float64)

    out_dir.mkdir(parents=True, exist_ok=True)
    pred_npz = out_dir / f"preds_{tag}_{split}.npz"
    eval_json = out_dir / f"mmff_eval_{tag}_{split}.json"
    np.savez_compressed(pred_npz, **save_dict)

    cmd = [
        str(VENV_TOOLS_PY),
        str(PREP_SCRIPT),
        "--eval-npz",
        str(pred_npz),
        "--molecule",
        data["molecule"],
        "--split",
        split,
        "--out-json",
        str(eval_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"RDKit external eval failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return json.loads(eval_json.read_text())


# ==============================================================================
# 5. Fair Per-(Molecule, Arch) Validation LR Sweep (seed=42)
# ==============================================================================

def run_hp_sweep_cand3(
    device: torch.device,
    molecule: str = "aspirin",
    steps: int = 1200,
    batch_size: int = 32,
    lrs: Tuple[float, ...] = (3e-3, 1e-3, 3e-4),
    out_dir: Path = OUT_DIR,
) -> Dict[str, Any]:
    data = load_cand3_npz(molecule)
    sweep_out: Dict[str, Any] = {"molecule": molecule, "seed": 42, "steps": steps, "models": {}}

    for arch in CAND3_NEURAL_MODELS:
        trials: List[Dict[str, Any]] = []
        best_lr = lrs[1] if len(lrs) > 1 else lrs[0]
        best_score = float("inf")
        best_any_lr, best_any_score = best_lr, float("inf")
        for lr in lrs:
            _, info = train_cand3_model(
                arch=arch, data=data, device=device, seed=42, lr=lr, steps=steps, batch_size=batch_size, t_train=16
            )
            score = float(info["val_best_kabsch_rmsd_A"] + info["val_best_dist_rmse_A"])
            n_skip = int(info["n_skipped_nonfinite"])
            trials.append({
                "lr": lr,
                "val_kabsch_rmsd_A": info["val_best_kabsch_rmsd_A"],
                "val_dist_rmse_A": info["val_best_dist_rmse_A"],
                "val_step_resid_A": info["val_best_step_resid_A"],
                "nan_steps": info["nan_steps"],
                "n_skipped_nonfinite": n_skip,
                "train_sec": info["train_sec"],
            })
            if math.isfinite(score) and score < best_any_score:
                best_any_score, best_any_lr = score, lr
            if math.isfinite(score) and n_skip == 0 and score < best_score:
                best_score = score
                best_lr = lr
        if not math.isfinite(best_score):
            best_lr, best_score = best_any_lr, best_any_score
        sweep_out["models"][arch] = {"best_lr": best_lr, "best_val_score": best_score, "trials": trials}
        print(f"[HP SWEEP CAND3 | {molecule}] {arch:22s}: best_lr={best_lr:.1e}, val_score={best_score:.5f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    mol_path = out_dir / f"hp_sweep_cand3_{molecule}.json"
    mol_path.write_text(json.dumps(sweep_out, indent=2))

    reg_path = out_dir / "hp_sweep_cand3.json"
    reg: Dict[str, Any] = json.loads(reg_path.read_text()) if reg_path.exists() else {"by_molecule": {}}
    if "by_molecule" not in reg:
        reg["by_molecule"] = {}
    reg["by_molecule"][molecule] = sweep_out
    reg_path.write_text(json.dumps(reg, indent=2))
    return sweep_out


def _lookup_cand3_lr(out_dir: Path, molecule: str, arch: str) -> float:
    mol_hp = out_dir / f"hp_sweep_cand3_{molecule}.json"
    if mol_hp.exists():
        hp = json.loads(mol_hp.read_text())
        if arch in hp.get("models", {}):
            return float(hp["models"][arch]["best_lr"])
    reg_hp = out_dir / "hp_sweep_cand3.json"
    if reg_hp.exists():
        reg = json.loads(reg_hp.read_text())
        mol_entry = reg.get("by_molecule", {}).get(molecule, {})
        if arch in mol_entry.get("models", {}):
            return float(mol_entry["models"][arch]["best_lr"])
    return 1e-3


# ==============================================================================
# 6. CLI Entrypoint
# ==============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="Candidate 3: Iterative Zero-LN 3D Conformer Optimizer")
    p.add_argument("--mode", choices=["train_eval", "sweep_hp"], default="train_eval")
    p.add_argument("--molecule", choices=list(cm.DATASET_SPECS.keys()) + ["all"], default="aspirin")
    p.add_argument("--arch", choices=CAND3_MODELS, default="opt_cayley_elsasser")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--t-train", type=int, default=16)
    p.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "sweep_hp":
        mols = list(cm.DATASET_SPECS.keys()) if args.molecule == "all" else [args.molecule]
        for mname in mols:
            run_hp_sweep_cand3(
                device=device, molecule=mname, steps=args.steps,
                batch_size=args.batch_size, out_dir=out_dir,
            )
        return

    if args.molecule == "all":
        raise ValueError("--molecule all is supported only with --mode sweep_hp")

    data = load_cand3_npz(args.molecule)

    if args.arch == "rdkit_mmff94s":
        prep_sum_path = DATA_DIR / f"{args.molecule}_prep_summary.json"
        prep_sum = json.loads(prep_sum_path.read_text()) if prep_sum_path.exists() else {}
        res = {
            "molecule": args.molecule,
            "arch": "rdkit_mmff94s",
            "ignore_interfrag_interactions": False,
            "test_dft": {
                "init_delta_E_mean": round(float(np.mean(data["test_dft_E0_mmff"] - data["test_dft_E_star_mmff"])), 4),
                "delta_E_mean": 0.0,
                "ms_per_conformer": round(float(np.mean(data["test_dft_time_ms"])), 4),
                "classical_baselines": prep_sum.get("classical_baselines", {}).get("test_dft", {}),
                "memorizer_1template_baseline": prep_sum.get("memorizer_1template_baseline", {}).get("test_dft", {}),
            },
            "test_noisy": {
                "init_delta_E_mean": round(float(np.mean(data["test_noisy_E0_mmff"] - data["test_noisy_E_star_mmff"])), 4),
                "delta_E_mean": 0.0,
                "ms_per_conformer": round(float(np.mean(data["test_noisy_time_ms"])), 4),
                "classical_baselines": prep_sum.get("classical_baselines", {}).get("test_noisy", {}),
                "memorizer_1template_baseline": prep_sum.get("memorizer_1template_baseline", {}).get("test_noisy", {}),
            },
        }
        out_file = out_dir / f"cand3_{args.molecule}_rdkit_mmff94s.json"
        out_file.write_text(json.dumps(res, indent=2))
        print(f"[CAND3 BASELINE] {out_file.name}: saved classical & memorizer baselines")
        return

    lr = args.lr if args.lr is not None else _lookup_cand3_lr(out_dir, args.molecule, args.arch)

    model, train_info = train_cand3_model(
        arch=args.arch, data=data, device=device, seed=args.seed, lr=lr,
        steps=args.steps, batch_size=args.batch_size, t_train=args.t_train,
    )

    tag = f"{args.molecule}_{args.arch}_s{args.seed}"
    eval_dft = evaluate_cand3_external_mmff(model, data, device, split="test_dft", out_dir=out_dir / "preds", tag=tag)
    eval_noisy = evaluate_cand3_external_mmff(model, data, device, split="test_noisy", out_dir=out_dir / "preds", tag=tag)

    res = {
        "molecule": args.molecule,
        "arch": args.arch,
        "seed": args.seed,
        "train": train_info,
        "eval_test_dft": eval_dft,
        "eval_test_noisy": eval_noisy,
    }
    out_file = out_dir / f"cand3_{tag}.json"
    out_file.write_text(json.dumps(res, indent=2))
    t16 = eval_dft["horizons"]["T16"]
    t256 = eval_dft["horizons"]["T256"]
    print(
        f"[CAND3 DONE] {out_file.name} | T16 dE={t16['delta_E_mean_valid']} valid={t16['bond_valid_pct']}% "
        f"| T256 dE={t256['delta_E_mean_valid']} valid={t256['bond_valid_pct']}% norm={t256['norm_ratio_T_over_16']}"
    )


if __name__ == "__main__":
    main()
