#!/usr/bin/env python3
"""cand1_scf_potential.py: Candidate 1 — Conservative Weight-Tied Looped SCF Potential.

Energy:  E(R; T) = E_{0,cov}(R) + E_theta(R; T)   (or pure E_theta with --no-layer0)
Forces:  F(R; T) = -grad_R E(R; T)                (exact autograd conservative force)

Models (7 total, all neural models matched ~39K total / ~34K core params within +/-2%):
  - layer0_cov_only       : Conservative 1-2 + 1-3 harmonic prior only
  - cayley_elsasser_scf   : Pure Zero-LN Cayley SU(2) + Elsasser + SwiGLU (NO Cl(1,2))
  - b1_rmsnorm_scf        : Fair Pre-RMSNorm Looped Transformer (active final_norm=RMSNorm)
  - dyt_scf               : Fair Zero-LN DynamicTanh Looped Transformer (active final_norm=DyT)
  - derf_scf              : Fair Zero-LN Derf Looped Transformer (active final_norm=Derf)
  - egnn_cons             : 4-layer smooth Conservative EGNN (with per-layer 3D coord updates)
  - schnet_cons           : 4-layer smooth Conservative SchNet (shifted-softplus CFConv)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import common_models as cm

CAND1_MODELS: List[str] = [
    "layer0_cov_only",
    "cayley_elsasser_scf",
    "b1_rmsnorm_scf",
    "dyt_scf",
    "derf_scf",
    "egnn_cons",
    "schnet_cons",
]

CAND1_LOOPED_MODELS: Tuple[str, ...] = (
    "cayley_elsasser_scf",
    "b1_rmsnorm_scf",
    "dyt_scf",
    "derf_scf",
)

CAND1_ZEROLN_MODELS: Tuple[str, ...] = (
    "layer0_cov_only",
    "cayley_elsasser_scf",
    "dyt_scf",
    "derf_scf",
    "egnn_cons",
    "schnet_cons",
)

OUT_DIR = Path(__file__).resolve().parent / "results_cand1"


# ==============================================================================
# 1. Conservative SCF Potential Wrapper
# ==============================================================================

class ConservativeSCFPotential(nn.Module):
    """Unified conservative energy & force model E(R; T) = E_0_cov(R) + E_theta(R; T)."""

    def __init__(
        self,
        arch: str,
        r_cut: float,
        layer0: Optional[cm.HarmonicCovEnergy0] = None,
        e_shift_init: float = 0.0,
    ) -> None:
        super().__init__()
        if arch not in CAND1_MODELS:
            raise ValueError(f"Unknown Candidate 1 arch={arch}")
        self.arch = arch
        self.r_cut = float(r_cut)
        self.is_looped = arch in CAND1_LOOPED_MODELS
        self.layer0 = copy.deepcopy(layer0) if layer0 is not None else None
        if self.layer0 is not None:
            for p in self.layer0.parameters():
                p.requires_grad_(False)

        self.encoder: Optional[cm.MolGeometryEncoder] = None
        self.loop_block: Optional[nn.Module] = None
        self.energy_head: Optional[nn.Module] = None
        self.graph_net: Optional[nn.Module] = None
        self.e_bias: Optional[nn.Parameter] = None

        if arch == "layer0_cov_only":
            assert self.layer0 is not None, "layer0_cov_only requires HarmonicCovEnergy0!"
        elif arch in CAND1_LOOPED_MODELS:
            d = 64
            H = 4
            self.encoder = cm.MolGeometryEncoder(d_model=d, n_heads=H, r_cut=r_cut, n_rbf=16)
            if arch == "cayley_elsasser_scf":
                self.loop_block = cm.CayleyElsasserMolBlock(d_model=d, n_heads=H, h_ff=20)
            elif arch == "b1_rmsnorm_scf":
                self.loop_block = cm.B1RMSNormMolBlock(d_model=d, n_heads=H, d_ff=46, res_scale=0.25)
            elif arch == "dyt_scf":
                self.loop_block = cm.DyTMolBlock(d_model=d, n_heads=H, d_ff=46, res_scale=0.25)
            elif arch == "derf_scf":
                self.loop_block = cm.DerfMolBlock(d_model=d, n_heads=H, d_ff=46, res_scale=0.25)
            self.energy_head = nn.Sequential(
                nn.Linear(d, d // 2),
                nn.SiLU(),
                nn.Linear(d // 2, 1),
            )
            nn.init.normal_(self.energy_head[-1].weight, mean=0.0, std=0.1)
            nn.init.zeros_(self.energy_head[-1].bias)
            self.e_bias = nn.Parameter(torch.tensor([float(e_shift_init)]))
        elif arch == "egnn_cons":
            self.graph_net = cm.ConservativeEGNN(r_cut=r_cut, n_layers=4, d_h=37, d_msg=37, n_rbf=16)
            with torch.no_grad():
                self.graph_net.e_bias.fill_(float(e_shift_init))
        elif arch == "schnet_cons":
            self.graph_net = cm.ConservativeSchNet(r_cut=r_cut, n_layers=4, d_h=46, d_filter=46, n_rbf=16)
            with torch.no_grad():
                self.graph_net.e_bias.fill_(float(e_shift_init))

    def _run_loop(
        self,
        R: Tensor,
        z_idx: Tensor,
        n_loops: int,
        track_norms: bool = False,
    ) -> Tuple[Tensor, Optional[List[float]]]:
        assert self.encoder is not None and self.loop_block is not None and self.energy_head is not None
        x0, edge_bias, _, _, f_cut, _, eye = self.encoder(R, z_idx)
        h = x0
        norms: Optional[List[float]] = [] if track_norms else None

        if isinstance(self.loop_block, cm.CayleyElsasserMolBlock):
            ext_fields = self.loop_block.project_coil(x0)
            I0 = self.loop_block.precompute_I0(x0[..., : self.loop_block.d_half])
            for _ in range(n_loops):
                h = self.loop_block(h, ext_fields, I0, edge_bias, f_cut, eye)
                if norms is not None:
                    norms.append(float(h.detach().float().norm(dim=-1).mean().item()))
            h_out = h
        else:
            assert isinstance(self.loop_block, cm._NormedTransformerMolBlock)
            u_proj = self.loop_block.project_input(x0)
            for _ in range(n_loops):
                h = self.loop_block(h, u_proj, edge_bias, f_cut, eye)
                if norms is not None:
                    norms.append(float(h.detach().float().norm(dim=-1).mean().item()))
            h_out = self.loop_block.readout_state(h)

        e_atom = self.energy_head(h_out).squeeze(-1)  # [B, A]
        assert self.e_bias is not None
        e_theta = e_atom.sum(dim=-1) + self.e_bias.to(R.dtype)
        return e_theta, norms

    def energy(self, R: Tensor, z_idx: Tensor, n_loops: int = 8) -> Tensor:
        e_tot = self.layer0.energy(R) if self.layer0 is not None else torch.zeros(R.shape[0], dtype=R.dtype, device=R.device)
        if self.arch == "layer0_cov_only":
            return e_tot
        if self.is_looped:
            e_theta, _ = self._run_loop(R, z_idx, n_loops=n_loops, track_norms=False)
            return e_tot + e_theta
        assert self.graph_net is not None
        return e_tot + self.graph_net.energy(R, z_idx)

    def energy_and_forces(
        self,
        R: Tensor,
        z_idx: Tensor,
        n_loops: int = 8,
        create_graph: bool = False,
        track_norms: bool = False,
    ) -> Tuple[Tensor, Tensor, Optional[List[float]]]:
        R_in = R if R.requires_grad else R.detach().requires_grad_(True)
        e_base = self.layer0.energy(R_in) if self.layer0 is not None else torch.zeros(R_in.shape[0], dtype=R_in.dtype, device=R_in.device)
        norms: Optional[List[float]] = None
        if self.arch == "layer0_cov_only":
            E = e_base
        elif self.is_looped:
            e_theta, norms = self._run_loop(R_in, z_idx, n_loops=n_loops, track_norms=track_norms)
            E = e_base + e_theta
        else:
            assert self.graph_net is not None
            E = e_base + self.graph_net.energy(R_in, z_idx)
        grad_R = torch.autograd.grad(
            E.sum(), R_in, create_graph=create_graph, retain_graph=create_graph
        )[0]
        return E, -grad_R, norms


def build_cand1_model(
    arch: str,
    mol: Dict[str, Any],
    device: torch.device,
    layer0: Optional[cm.HarmonicCovEnergy0] = None,
    use_layer0: bool = True,
) -> ConservativeSCFPotential:
    l0 = layer0 if use_layer0 else None
    e_shift = 0.0 if (l0 is not None) else float(mol["E_mean_train"])
    model = ConservativeSCFPotential(arch=arch, r_cut=mol["r_cut"], layer0=l0, e_shift_init=e_shift)
    return model.to(device)


# ==============================================================================
# 2. Static Evaluation & SCF Loop-Depth Extrapolation (T = 8, 16, 32, 64)
# ==============================================================================

def eval_static_split(
    model: ConservativeSCFPotential,
    mol: Dict[str, Any],
    indices: np.ndarray,
    device: torch.device,
    n_loops: int = 8,
    batch_size: int = 64,
    dtype: torch.dtype = torch.float32,
    compute_fp_resid: bool = False,
) -> Dict[str, Any]:
    """Evaluate Force MAE/RMSE/Cosine, Energy MAE, state norms, and fixed-point convergence ||F(T)-F(T-1)||."""
    model.eval()
    z_idx = torch.tensor(mol["z_idx"], dtype=torch.long, device=device)
    R_all = mol["R_all"][indices]
    F_all = mol["F_all"][indices]
    E_all = mol["E_all"][indices]

    f_abs_sum = 0.0
    f_sq_sum = 0.0
    f_count = 0
    f_cos_list: List[float] = []
    e_abs_list: List[float] = []
    fp_resid_sq = 0.0
    fp_resid_cnt = 0
    norm_t8_list: List[float] = []
    norm_tT_list: List[float] = []

    orig_dtype = next((p.dtype for p in model.parameters() if p.requires_grad), torch.float32)
    need_cast = (dtype != orig_dtype) and (model.arch != "layer0_cov_only")
    eval_model = copy.deepcopy(model).to(dtype=dtype) if need_cast else model
    eval_model.eval()

    for b0 in range(0, len(indices), batch_size):
        b1 = min(len(indices), b0 + batch_size)
        R_b = torch.tensor(R_all[b0:b1], dtype=dtype, device=device, requires_grad=True)
        F_t = torch.tensor(F_all[b0:b1], dtype=dtype, device=device)
        E_t = torch.tensor(E_all[b0:b1], dtype=dtype, device=device)

        E_p, F_p, norms = eval_model.energy_and_forces(
            R_b, z_idx, n_loops=n_loops, create_graph=False, track_norms=(eval_model.is_looped and n_loops >= 8)
        )
        diff_f = (F_p - F_t).detach()
        f_abs_sum += float(diff_f.abs().sum().item())
        f_sq_sum += float((diff_f * diff_f).sum().item())
        f_count += int(diff_f.numel())
        e_abs_list.extend((E_p - E_t).detach().abs().cpu().numpy().tolist())

        # Per-atom force cosine similarity
        cos_a = F.cosine_similarity(F_p.detach(), F_t, dim=-1)
        f_cos_list.append(float(cos_a.mean().item()))

        if norms is not None and len(norms) >= 8:
            norm_t8_list.append(norms[7])
            norm_tT_list.append(norms[-1])

        if compute_fp_resid and eval_model.is_looped and n_loops >= 2:
            R_b2 = torch.tensor(R_all[b0:b1], dtype=dtype, device=device, requires_grad=True)
            _, F_prev, _ = eval_model.energy_and_forces(
                R_b2, z_idx, n_loops=n_loops - 1, create_graph=False, track_norms=False
            )
            dfp = (F_p.detach() - F_prev.detach())
            fp_resid_sq += float((dfp * dfp).sum().item())
            fp_resid_cnt += int(dfp.numel())

    norm_ratio = None
    if norm_t8_list and norm_tT_list:
        norm_ratio = float(np.mean(norm_tT_list) / max(1e-12, float(np.mean(norm_t8_list))))

    return {
        "n_loops": int(n_loops) if model.is_looped else 1,
        "force_mae": round(f_abs_sum / max(1, f_count), 5),
        "force_rmse": round(math.sqrt(f_sq_sum / max(1, f_count)), 5),
        "force_cos": round(float(np.mean(f_cos_list)), 5),
        "energy_mae": round(float(np.mean(e_abs_list)), 5),
        "norm_ratio_T_over_8": round(norm_ratio, 5) if norm_ratio is not None else None,
        "fp_force_resid_rms": round(math.sqrt(fp_resid_sq / max(1, fp_resid_cnt)), 5) if fp_resid_cnt > 0 else None,
    }


# ==============================================================================
# 3. Training Loop (Joint Force + Energy Loss, Second-Order create_graph=True)
# ==============================================================================

def train_cand1_model(
    arch: str,
    mol: Dict[str, Any],
    device: torch.device,
    seed: int = 42,
    lr: float = 1e-3,
    steps: int = 2000,
    batch_size: int = 32,
    t_train: int = 8,
    use_layer0: bool = True,
    layer0: Optional[cm.HarmonicCovEnergy0] = None,
    grad_clip: float = 1.0,
    ema_decay: float = 0.995,
) -> Tuple[ConservativeSCFPotential, Dict[str, Any]]:
    """Train a Candidate 1 conservative model on N_train=500 frames."""
    cm.seed_everything(seed)
    t0 = time.perf_counter()

    if use_layer0 and layer0 is None:
        layer0, l0_stats = cm.fit_harmonic_cov_energy0(mol, device=device, steps=800, lr=0.1, seed=seed)
    else:
        l0_stats = {}

    model = build_cand1_model(arch, mol, device=device, layer0=layer0, use_layer0=use_layer0)
    zero_ln_ok, found_norms = cm.audit_zero_ln(model)
    pcounts = cm.count_params(model)

    if arch == "layer0_cov_only":
        val_m = eval_static_split(model, mol, mol["val_idx"], device, n_loops=1, dtype=torch.float64)
        return model, {
            "arch": arch,
            "seed": seed,
            "lr": 0.0,
            "steps": 0,
            "use_layer0": True,
            "layer0_stats": l0_stats,
            "params": pcounts,
            "zero_ln_ok": zero_ln_ok,
            "found_norms": found_norms,
            "val_best_force_mae": val_m["force_mae"],
            "selected_weights": "layer0",
            "train_sec": round(time.perf_counter() - t0, 3),
        }

    # Prepare training tensors strictly from mol["train_idx"]
    tr_idx = mol["train_idx"]
    R_tr = torch.tensor(mol["R_all"][tr_idx], dtype=torch.float32, device=device)
    F_tr = torch.tensor(mol["F_all"][tr_idx], dtype=torch.float32, device=device)
    E_tr = torch.tensor(mol["E_all"][tr_idx], dtype=torch.float32, device=device)
    z_idx = torch.tensor(mol["z_idx"], dtype=torch.long, device=device)
    N_tr = len(tr_idx)

    opt = torch.optim.AdamW(cm.make_adamw_param_groups(model, lr=lr, weight_decay=1e-4))
    warmup = max(1, min(100, steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    ema = cm.ModelEMA(model, decay=ema_decay)

    rng = np.random.default_rng(seed + 1000)
    nan_steps = 0
    n_skipped_nonfinite = 0
    loss_hist: List[float] = []

    model.train()
    for step in range(1, steps + 1):
        b_idx = rng.integers(0, N_tr, size=min(batch_size, N_tr))
        R_b = R_tr[b_idx].detach().requires_grad_(True)
        F_b = F_tr[b_idx]
        E_b = E_tr[b_idx]

        opt.zero_grad(set_to_none=True)
        E_p, F_p, _ = model.energy_and_forces(R_b, z_idx, n_loops=t_train, create_graph=True)
        loss_f = F.mse_loss(F_p, F_b)
        loss_e = F.mse_loss(E_p, E_b)
        loss = 0.99 * loss_f + 0.01 * loss_e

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
            loss_hist.append(round(float(loss.item()), 4))

    # Select raw vs EMA strictly on validation split (ZERO test leakage!)
    val_raw = eval_static_split(model, mol, mol["val_idx"], device, n_loops=t_train, dtype=torch.float32)
    backup = ema.apply_to(model)
    val_ema = eval_static_split(model, mol, mol["val_idx"], device, n_loops=t_train, dtype=torch.float32)
    if val_ema["force_mae"] <= val_raw["force_mae"]:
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
        "t_train": t_train if model.is_looped else 1,
        "use_layer0": use_layer0,
        "layer0_stats": l0_stats,
        "params": pcounts,
        "zero_ln_ok": zero_ln_ok,
        "found_norms": found_norms,
        "nan_steps": nan_steps,
        "n_skipped_nonfinite": n_skipped_nonfinite,
        "E_offset_kcal": mol.get("E_offset_kcal", 0.0),
        "val_raw_force_mae": val_raw["force_mae"],
        "val_ema_force_mae": val_ema["force_mae"],
        "val_best_force_mae": val_best["force_mae"],
        "val_best_energy_mae": val_best["energy_mae"],
        "selected_weights": selected,
        "loss_trace": loss_hist,
        "train_sec": round(train_sec, 3),
        "ms_per_train_step": round(1000.0 * train_sec / max(1, steps), 3),
    }


# ==============================================================================
# 4. Full Evaluation: SCF Depth Extrapolation + 1.0 ps & 5.0 ps NVE Rollouts
# ==============================================================================

def evaluate_cand1_full(
    model: ConservativeSCFPotential,
    mol: Dict[str, Any],
    device: torch.device,
    seed: int = 42,
    n_rollouts: Optional[int] = None,
    horizons_ps: Tuple[float, ...] = (1.0, 5.0),
    rollout_loops: Tuple[int, ...] = (8, 32),
    rollout_cfg: Optional[Dict[int, Tuple[int, Tuple[float, ...]]]] = None,
    force_dtype: torch.dtype = torch.float64,
    save_traj_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run static SCF depth sweep (T=8,16,32,64) and symplectic FP64 NVE rollouts."""
    model.eval()
    t_eval_list = [8, 16, 32, 64] if model.is_looped else [1]
    scf_depth: Dict[str, Any] = {}
    for T in t_eval_list:
        scf_depth[f"T{T}"] = eval_static_split(
            model, mol, mol["test_idx"], device,
            n_loops=T, dtype=torch.float32, compute_fp_resid=model.is_looped,
        )

    # Symplectic FP64 Velocity Verlet rollouts (per-T configurable n_rollouts & horizons_ps)
    dt_fs = mol["dt_fs"]
    z_idx = torch.tensor(mol["z_idx"], dtype=torch.long, device=device)

    # Prepare model in requested force_dtype (FP64 gives exact conservative shadow-energy conservation!)
    roll_model = copy.deepcopy(model).to(device=device, dtype=force_dtype)
    roll_model.eval()

    if rollout_cfg is None:
        n_roll_def = int(n_rollouts) if n_rollouts is not None else int(mol["n_roll_default"])
        loop_list = list(rollout_loops) if model.is_looped else [1]
        cfg_map: Dict[int, Tuple[int, Tuple[float, ...]]] = {
            T: (n_roll_def, tuple(horizons_ps)) for T in loop_list
        }
    else:
        cfg_map = rollout_cfg

    rollouts_report: Dict[str, Any] = {}

    for T, (n_roll_T, h_ps_T) in cfg_map.items():
        if n_roll_T <= 0 or len(h_ps_T) == 0:
            continue
        max_ps_T = max(h_ps_T)
        max_steps_T = int(round((max_ps_T * 1000.0) / dt_fs))
        win = cm.sample_rollout_windows(mol, split="test", horizon_steps=max_steps_T, n_rollouts=n_roll_T)

        t_r0 = time.perf_counter()

        def _force_fn(R_fp64: Tensor, state: Optional[Any], T_cur: int = T) -> Tuple[Tensor, Optional[Tensor], Optional[Any]]:
            R_in = R_fp64.to(dtype=force_dtype).detach().requires_grad_(True)
            E_p, F_p, _ = roll_model.energy_and_forces(R_in, z_idx, n_loops=T_cur, create_graph=False)
            F64 = F_p.detach().to(dtype=torch.float64)
            # Zero any FP32 numerical residual COM drift when force_dtype=float32 (exact 0 in FP64 already)
            if force_dtype != torch.float64:
                F64 = F64 - F64.mean(dim=1, keepdim=True)
            return F64, E_p.detach().to(dtype=torch.float64), None

        roll = cm.verlet_nve_rollout(
            force_fn=_force_fn,
            R0=win["R"][:, 0],
            V0=win["V"][:, 0],
            masses=mol["masses"],
            dt_fs=dt_fs,
            n_steps=max_steps_T,
            device=device,
            batch_size=n_roll_T,
            record_stride=1,
        )
        roll_sec = time.perf_counter() - t_r0

        per_h: Dict[str, Any] = {
            "n_rollouts": int(n_roll_T),
            "horizons_ps": [float(x) for x in h_ps_T],
            "rollout_sec": round(roll_sec, 3),
            "force_dtype": str(force_dtype),
        }
        for h_ps in h_ps_T:
            h_steps = int(round((h_ps * 1000.0) / dt_fs))
            sub_roll = {
                "R": roll["R"][:, : h_steps + 1],
                "V": roll["V"][:, : h_steps + 1],
                "KE": roll["KE"][:, : h_steps + 1],
                "E_pot": roll["E_pot"][:, : h_steps + 1] if roll["E_pot"] is not None else None,
                "h_norm_ratio": None,
            }
            per_h[f"{h_ps:.1f}ps"] = cm.evaluate_md_rollout(
                sub_roll, win["R"][:, : h_steps + 1], win["V"][:, : h_steps + 1], mol, record_stride=1
            )
        rollouts_report[f"T{T}"] = per_h

        # Save trajectory archive on seed=42
        if save_traj_dir is not None and seed == 42:
            save_traj_dir.mkdir(parents=True, exist_ok=True)
            stride_save = max(1, max_steps_T // 1000)
            traj_path = save_traj_dir / f"traj_{mol['molecule']}_{model.arch}_T{T}_s{seed}.npz"
            np.savez_compressed(
                traj_path,
                R_pred=roll["R"][:, ::stride_save].astype(np.float32),
                V_pred=roll["V"][:, ::stride_save].astype(np.float32),
                R_true=win["R"][:, ::stride_save].astype(np.float32),
                KE_pred=roll["KE"][:, ::stride_save].astype(np.float64),
                E_pot_pred=(
                    roll["E_pot"][:, ::stride_save].astype(np.float64)
                    if roll["E_pot"] is not None
                    else np.array([])
                ),
                starts=win["starts"],
                dt_fs=dt_fs,
                stride_save=stride_save,
                z=mol["z"],
            )

    return {
        "scf_depth_extrap": scf_depth,
        "rollouts": rollouts_report,
    }


# ==============================================================================
# 5. Fair Per-(Molecule, Arch) Validation LR Sweep (seed=42)
# ==============================================================================

def run_hp_sweep_cand1(
    device: torch.device,
    molecule: str = "aspirin",
    steps: int = 1200,
    batch_size: int = 32,
    use_layer0: bool = True,
    lrs: Tuple[float, ...] = (3e-3, 1e-3, 3e-4),
    out_dir: Path = OUT_DIR,
) -> Dict[str, Any]:
    mol = cm.load_molecule_dataset(molecule, heavy_only=False)
    layer0 = None
    if use_layer0:
        layer0, _ = cm.fit_harmonic_cov_energy0(mol, device=device, steps=800, lr=0.1, seed=42)

    sweep_out: Dict[str, Any] = {
        "molecule": molecule,
        "seed": 42,
        "steps": steps,
        "use_layer0": use_layer0,
        "models": {},
    }
    for arch in CAND1_MODELS:
        if arch == "layer0_cov_only":
            continue
        trials: List[Dict[str, Any]] = []
        best_lr = lrs[1] if len(lrs) > 1 else lrs[0]
        best_mae = float("inf")
        best_any_lr = best_lr
        best_any_mae = float("inf")
        for lr in lrs:
            _, info = train_cand1_model(
                arch=arch, mol=mol, device=device, seed=42, lr=lr, steps=steps,
                batch_size=batch_size, t_train=8, use_layer0=use_layer0, layer0=layer0,
            )
            mae = float(info["val_best_force_mae"])
            n_skip = int(info["n_skipped_nonfinite"])
            trials.append({
                "lr": lr,
                "val_force_mae": mae,
                "val_energy_mae": info["val_best_energy_mae"],
                "nan_steps": info["nan_steps"],
                "n_skipped_nonfinite": n_skip,
                "train_sec": info["train_sec"],
            })
            if math.isfinite(mae) and mae < best_any_mae:
                best_any_mae = mae
                best_any_lr = lr
            if math.isfinite(mae) and n_skip == 0 and mae < best_mae:
                best_mae = mae
                best_lr = lr
        if not math.isfinite(best_mae):
            best_lr, best_mae = best_any_lr, best_any_mae
        sweep_out["models"][arch] = {"best_lr": best_lr, "best_val_force_mae": best_mae, "trials": trials}
        print(f"[HP SWEEP CAND1 | {molecule}] {arch:22s}: best_lr={best_lr:.1e}, val_F_MAE={best_mae:.4f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "nolayer0" if not use_layer0 else "layer0"
    mol_path = out_dir / f"hp_sweep_cand1_{molecule}_{tag}.json"
    mol_path.write_text(json.dumps(sweep_out, indent=2))

    # Maintain combined per-(molecule, arch) registry
    reg_path = out_dir / f"hp_sweep_cand1_{tag}.json"
    reg: Dict[str, Any] = json.loads(reg_path.read_text()) if reg_path.exists() else {"by_molecule": {}}
    if "by_molecule" not in reg:
        reg["by_molecule"] = {}
    reg["by_molecule"][molecule] = sweep_out
    reg_path.write_text(json.dumps(reg, indent=2))
    return sweep_out


def _parse_ps_list(s: str) -> Tuple[float, ...]:
    vals = [float(tok.strip()) for tok in s.split(",") if tok.strip()]
    return tuple(vals)


def _lookup_cand1_lr(out_dir: Path, molecule: str, arch: str, tag: str) -> float:
    mol_hp = out_dir / f"hp_sweep_cand1_{molecule}_{tag}.json"
    if mol_hp.exists():
        hp = json.loads(mol_hp.read_text())
        if arch in hp.get("models", {}):
            return float(hp["models"][arch]["best_lr"])
    reg_hp = out_dir / f"hp_sweep_cand1_{tag}.json"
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
    p = argparse.ArgumentParser(description="Candidate 1: Conservative Weight-Tied Looped SCF Potential")
    p.add_argument("--mode", choices=["train_eval", "sweep_hp"], default="train_eval")
    p.add_argument("--molecule", choices=list(cm.DATASET_SPECS.keys()) + ["all"], default="aspirin")
    p.add_argument("--arch", choices=CAND1_MODELS, default="cayley_elsasser_scf")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--t-train", type=int, default=8)
    p.add_argument("--no-layer0", action="store_true", help="Pure-neural ablation without HarmonicCovEnergy0")
    p.add_argument("--n-rollouts", type=int, default=None, help="Override rollout count for all T")
    p.add_argument("--rollout-n-t8", type=int, default=20, help="Number of NVE rollouts at T=8 (and non-looped T=1)")
    p.add_argument("--rollout-n-t32", type=int, default=10, help="Number of NVE rollouts at T=32")
    p.add_argument("--rollout-ps-t8", type=str, default="1.0,5.0", help="Comma-separated horizons (ps) at T=8 / T=1")
    p.add_argument("--rollout-ps-t32", type=str, default="1.0", help="Comma-separated horizons (ps) at T=32")
    p.add_argument("--rollout-dtype", choices=["float64", "float32"], default="float64")
    p.add_argument("--skip-rollout", action="store_true")
    p.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_layer0 = not args.no_layer0

    if args.mode == "sweep_hp":
        mols = list(cm.DATASET_SPECS.keys()) if args.molecule == "all" else [args.molecule]
        for mname in mols:
            run_hp_sweep_cand1(
                device=device, molecule=mname, steps=args.steps,
                batch_size=args.batch_size, use_layer0=use_layer0, out_dir=out_dir,
            )
        return

    if args.molecule == "all":
        raise ValueError("--molecule all is supported only with --mode sweep_hp")

    # Load best per-(molecule, arch) LR from sweep file if --lr not explicitly provided
    tag = "nolayer0" if not use_layer0 else "layer0"
    lr = args.lr if args.lr is not None else _lookup_cand1_lr(out_dir, args.molecule, args.arch, tag)

    mol = cm.load_molecule_dataset(args.molecule, heavy_only=False)
    model, train_info = train_cand1_model(
        arch=args.arch, mol=mol, device=device, seed=args.seed, lr=lr,
        steps=args.steps, batch_size=args.batch_size, t_train=args.t_train, use_layer0=use_layer0,
    )

    f_dtype = torch.float64 if args.rollout_dtype == "float64" else torch.float32
    if args.skip_rollout:
        eval_info = {
            "scf_depth_extrap": {
                f"T{T}": eval_static_split(model, mol, mol["test_idx"], device, n_loops=T, compute_fp_resid=model.is_looped)
                for T in ([8, 16, 32, 64] if model.is_looped else [1])
            }
        }
    else:
        ps_t8 = _parse_ps_list(args.rollout_ps_t8)
        ps_t32 = _parse_ps_list(args.rollout_ps_t32)
        n_t8 = args.n_rollouts if args.n_rollouts is not None else args.rollout_n_t8
        n_t32 = args.n_rollouts if args.n_rollouts is not None else args.rollout_n_t32
        if model.is_looped:
            rollout_cfg: Dict[int, Tuple[int, Tuple[float, ...]]] = {8: (n_t8, ps_t8), 32: (n_t32, ps_t32)}
        else:
            rollout_cfg = {1: (n_t8, ps_t8)}
        eval_info = evaluate_cand1_full(
            model, mol, device=device, seed=args.seed,
            rollout_cfg=rollout_cfg, force_dtype=f_dtype,
            save_traj_dir=out_dir / "trajectories",
        )

    res = {"train": train_info, "eval": eval_info}
    out_file = out_dir / f"cand1_{args.molecule}_{args.arch}_{tag}_s{args.seed}.json"
    out_file.write_text(json.dumps(res, indent=2))
    print(f"[CAND1 DONE] {out_file.name} | val_F_MAE={train_info['val_best_force_mae']:.4f} | T8_test_F_MAE={eval_info['scf_depth_extrap'].get('T8', eval_info['scf_depth_extrap'].get('T1'))['force_mae']:.4f}")


if __name__ == "__main__":
    main()
