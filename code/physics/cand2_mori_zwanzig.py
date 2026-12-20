#!/usr/bin/env python3
"""cand2_mori_zwanzig.py: Candidate 2 — Coarse-Grained Heavy-Atom Mori-Zwanzig Dynamics.

Molecules (all hydrogens stripped, z > 1):
  - MD22 Ac-Ala3-NHMe (20 heavy atoms, dt = 1.0 fs)
  - MD22 AT-AT        (38 heavy atoms, dt = 1.0 fs, 4 heavy WC N...O/N...N H-bond pairs)

Models (7 total, all matched ~47.5K total neural params within +/-2%, trained on IDENTICAL unified windows & steps):
  Stage 1 — Stateless Conservative PMF Baselines (~47.5K params, 1800 static + 1500 rollout steps):
    - pmf_egnn_stateless   : E_0_heavy + 4-layer ConservativeEGNN (~48.1K)
    - pmf_schnet_stateless : E_0_heavy + 4-layer ConservativeSchNet (~47.4K)
  Stage 2 — Frozen E_PMF_base (~23.3K EGNN) + Residual Force Head (~24.2K, exact BPTT, 1800 + 1500 steps):
    - mz_cayley_elsasser   : Zero-LN Cayley SU(2) + Elsasser + SwiGLU memory (NO Cl(1,2))
    - mz_markov_stateless  : Strictly Markovian control (identical CayleyElsasser arch, resets h_prev=x_t every step)
    - mz_b1_rmsnorm        : Fair Pre-RMSNorm Transformer memory (active final_norm=RMSNorm)
    - mz_dyt               : Fair Zero-LN DynamicTanh Transformer memory (active final_norm=DyT)
    - mz_derf              : Fair Zero-LN Derf Transformer memory (active final_norm=Derf)

Strict physics invariants:
  - Strictly ZERO velocity inputs to F_mem (only R_heavy pairwise distances enter h_t).
  - Strictly antisymmetric central pair forces F_mem_ij = -F_mem_ji -> exact linear & angular momentum conservation.
  - Contiguous 16-step training windows strictly inside chronological train block (gap >= 2,000 frames to val/test).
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

CAND2_MOLECULES: Tuple[str, ...] = ("ac_ala3_nhme", "at_at")

CAND2_STATELESS_MODELS: Tuple[str, ...] = (
    "pmf_egnn_stateless",
    "pmf_schnet_stateless",
)

CAND2_MZ_MODELS: Tuple[str, ...] = (
    "mz_cayley_elsasser",
    "mz_markov_stateless",
    "mz_b1_rmsnorm",
    "mz_dyt",
    "mz_derf",
)

CAND2_MODELS: List[str] = list(CAND2_STATELESS_MODELS) + list(CAND2_MZ_MODELS)

CAND2_ZEROLN_MODELS: Tuple[str, ...] = (
    "pmf_egnn_stateless",
    "pmf_schnet_stateless",
    "mz_cayley_elsasser",
    "mz_markov_stateless",
    "mz_dyt",
    "mz_derf",
)

CAND2_DEFAULT_TRAIN_WINDOWS: int = 45  # 45 disjoint 16-step windows = 765 unique frames shared by ALL models

OUT_DIR = Path(__file__).resolve().parent / "results_cand2"


def build_cand2_unified_train_data(
    mol: Dict[str, Any],
    horizon_steps: int = 16,
    n_train_windows: int = CAND2_DEFAULT_TRAIN_WINDOWS,
    n_val_windows: int = 64,
) -> Dict[str, Any]:
    """Build ONE unified training dataset (win_tr + exact unique_train_idx) shared by ALL 7 Cand 2 models.

    Guarantees 100% unique-frame parity between Stage 1 (pmf_*, pmf_base) and Stage 2 (mz_*),
    with strict chronological gap >= 2,000 frames to val/test.
    """
    win_tr = cm.sample_rollout_windows(
        mol, split="train", horizon_steps=horizon_steps, n_rollouts=n_train_windows
    )
    win_va = cm.sample_rollout_windows(
        mol, split="val", horizon_steps=horizon_steps, n_rollouts=n_val_windows
    )
    starts = win_tr["starts"]
    offsets = np.arange(horizon_steps + 1, dtype=np.int64)[None, :]
    unique_train_idx = np.unique(starts[:, None] + offsets)
    assert int(unique_train_idx.min()) >= mol["train_block"][0] + 1
    assert int(unique_train_idx.max()) + 2000 <= mol["val_block"][0], "Cand 2 train->val gap < 2000!"
    return {
        "win_tr": win_tr,
        "win_va": win_va,
        "unique_train_idx": unique_train_idx,
        "n_train_windows": int(len(starts)),
        "n_unique_train_frames": int(len(unique_train_idx)),
        "horizon_steps": int(horizon_steps),
    }


# ==============================================================================
# 1. Stage 1: Stateless Conservative PMF Model
# ==============================================================================

class HeavyStatelessPMF(nn.Module):
    """Conservative heavy-atom PMF: E_PMF(R_heavy) = E_0_heavy(R_heavy) + E_neural(R_heavy)."""

    def __init__(
        self,
        kind: str,
        r_cut: float,
        layer0: cm.HarmonicCovEnergy0,
        size: str = "full48k",
    ) -> None:
        super().__init__()
        self.kind = kind
        self.size = size
        self.r_cut = float(r_cut)
        self.layer0 = copy.deepcopy(layer0)
        for p in self.layer0.parameters():
            p.requires_grad_(False)

        if kind == "egnn":
            if size == "base24k":
                self.net: nn.Module = cm.ConservativeEGNN(r_cut=r_cut, n_layers=4, d_h=28, d_msg=28, n_rbf=16)
            elif size == "full48k":
                self.net = cm.ConservativeEGNN(r_cut=r_cut, n_layers=4, d_h=41, d_msg=41, n_rbf=16)
            else:
                raise ValueError(f"Unknown size={size}")
        elif kind == "schnet":
            assert size == "full48k"
            self.net = cm.ConservativeSchNet(r_cut=r_cut, n_layers=4, d_h=51, d_filter=51, n_rbf=16)
        else:
            raise ValueError(f"Unknown PMF kind={kind}")

    def energy(self, R: Tensor, z_idx: Tensor) -> Tensor:
        return self.layer0.energy(R) + self.net.energy(R, z_idx)

    def energy_and_forces(
        self,
        R: Tensor,
        z_idx: Tensor,
        create_graph: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        R_in = R if R.requires_grad else R.detach().requires_grad_(True)
        E = self.energy(R_in, z_idx)
        grad_R = torch.autograd.grad(
            E.sum(), R_in, create_graph=create_graph, retain_graph=create_graph
        )[0]
        return E, -grad_R


# ==============================================================================
# 2. Stage 2: Recurrent Mori-Zwanzig Memory Residual Force Model
# ==============================================================================

class MoriZwanzigMemoryForce(nn.Module):
    """Recurrent non-Markovian heavy-atom residual force F_mem(R_heavy(t), h_t).

    Strictly ZERO velocity inputs. Strictly antisymmetric central pair forces -> exact linear
    & angular momentum conservation.
    """

    def __init__(
        self,
        arch: str,
        r_cut: float,
        pmf_base: HeavyStatelessPMF,
        f_max_mem: float = 50.0,
    ) -> None:
        super().__init__()
        if arch not in CAND2_MZ_MODELS:
            raise ValueError(f"Unknown MZ arch={arch}")
        self.arch = arch
        self.is_markov = (arch == "mz_markov_stateless")
        self.r_cut = float(r_cut)
        self.pmf_base = copy.deepcopy(pmf_base)
        for p in self.pmf_base.parameters():
            p.requires_grad_(False)

        d = 32
        H = 4
        self.d_model = d
        self.encoder = cm.MolGeometryEncoder(d_model=d, n_heads=H, r_cut=r_cut, n_rbf=16)
        if arch in ("mz_cayley_elsasser", "mz_markov_stateless"):
            self.mem_block: nn.Module = cm.CayleyElsasserMolBlock(d_model=d, n_heads=H, h_ff=92)
        elif arch == "mz_b1_rmsnorm":
            self.mem_block = cm.B1RMSNormMolBlock(d_model=d, n_heads=H, d_ff=154, res_scale=0.25)
        elif arch == "mz_dyt":
            self.mem_block = cm.DyTMolBlock(d_model=d, n_heads=H, d_ff=153, res_scale=0.25)
        elif arch == "mz_derf":
            self.mem_block = cm.DerfMolBlock(d_model=d, n_heads=H, d_ff=153, res_scale=0.25)

        self.pair_force_head = cm.SE3PairVectorHead(d_model=d, n_rbf=16, d_pair=20, max_mag=f_max_mem)

    def init_state(self, R0: Tensor, z_idx: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        """Initialize recurrent memory state h_0 (and constant Elsasser invariant I_0) from R_0 ONLY."""
        x0, _, _, _, _, _, _ = self.encoder(R0, z_idx)
        if isinstance(self.mem_block, cm.CayleyElsasserMolBlock):
            I0 = self.mem_block.precompute_I0(x0[..., : self.mem_block.d_half])
            return x0, I0
        return x0, None

    def memory_force_step(
        self,
        R: Tensor,
        z_idx: Tensor,
        state: Tuple[Tensor, Optional[Tensor]],
    ) -> Tuple[Tensor, Tuple[Tensor, Optional[Tensor]]]:
        """Advance recurrent memory state h_t -> h_{t+1} using ONLY R_heavy(t) and emit F_mem.

        For mz_markov_stateless (strictly Markovian control), h_prev and I0 are reset fresh from x_t
        at EVERY Verlet step (zero temporal memory across steps, identical params & architecture).
        """
        h_prev, I0 = state
        x_t, edge_bias, rbf, _, f_cut, u_ij, eye = self.encoder(R, z_idx)

        if self.is_markov:
            assert isinstance(self.mem_block, cm.CayleyElsasserMolBlock)
            h_in = x_t
            I0_cur = self.mem_block.precompute_I0(x_t[..., : self.mem_block.d_half])
            ext_fields = self.mem_block.project_coil(x_t)
            h_next = self.mem_block(h_in, ext_fields, I0_cur, edge_bias, f_cut, eye)
            F_mem = self.pair_force_head(h_next, rbf, f_cut, u_ij)
            return F_mem, (h_next, I0_cur)

        if isinstance(self.mem_block, cm.CayleyElsasserMolBlock):
            assert I0 is not None
            ext_fields = self.mem_block.project_coil(x_t)
            h_next = self.mem_block(h_prev, ext_fields, I0, edge_bias, f_cut, eye)
            h_read = h_next
        else:
            assert isinstance(self.mem_block, cm._NormedTransformerMolBlock)
            u_proj = self.mem_block.project_input(x_t)
            h_next = self.mem_block(h_prev, u_proj, edge_bias, f_cut, eye)
            h_read = self.mem_block.readout_state(h_next)  # Active final_norm!

        F_mem = self.pair_force_head(h_read, rbf, f_cut, u_ij)
        return F_mem, (h_next, I0)

    def total_force_step(
        self,
        R: Tensor,
        z_idx: Tensor,
        state: Tuple[Tensor, Optional[Tensor]],
        detach_pmf_from_R: bool = False,
        create_graph_pmf: Optional[bool] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tuple[Tensor, Optional[Tensor]]]:
        """Return (F_tot = F_pmf + F_mem, F_pmf, F_mem, next_state).

        When detach_pmf_from_R=False and R.requires_grad=True, exact second-order BPTT
        (-nabla^2 E_PMF) is preserved through frozen pmf_base via create_graph=True.
        """
        if detach_pmf_from_R:
            R_pmf = R.detach().requires_grad_(True)
            _, F_pmf = self.pmf_base.energy_and_forces(R_pmf, z_idx, create_graph=False)
            F_pmf = F_pmf.detach()
        else:
            cg = bool(R.requires_grad) if create_graph_pmf is None else bool(create_graph_pmf)
            R_pmf = R if R.requires_grad else R.detach().requires_grad_(True)
            _, F_pmf = self.pmf_base.energy_and_forces(R_pmf, z_idx, create_graph=cg)
        F_mem, next_state = self.memory_force_step(R, z_idx, state)
        return F_pmf + F_mem, F_pmf, F_mem, next_state


# ==============================================================================
# 3. Training Stage 1 (Conservative PMF) & Stage 2 (16-Step Mori-Zwanzig Windows)
# ==============================================================================

def eval_pmf_force_mae(
    pmf: HeavyStatelessPMF,
    mol: Dict[str, Any],
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> Dict[str, float]:
    pmf.eval()
    z_idx = torch.tensor(mol["z_idx"], dtype=torch.long, device=device)
    R_arr = mol["R_all"][indices]
    F_arr = mol["F_all"][indices]
    # Zero-net heavy force target (exact MS-CG projection onto momentum-conserving subspace)
    F_arr_zn = F_arr - F_arr.mean(axis=1, keepdims=True)

    abs_sum = 0.0
    sq_sum = 0.0
    cnt = 0
    for b0 in range(0, len(indices), batch_size):
        b1 = min(len(indices), b0 + batch_size)
        R_b = torch.tensor(R_arr[b0:b1], dtype=torch.float32, device=device, requires_grad=True)
        F_t = torch.tensor(F_arr_zn[b0:b1], dtype=torch.float32, device=device)
        _, F_p = pmf.energy_and_forces(R_b, z_idx, create_graph=False)
        d = (F_p.detach() - F_t)
        abs_sum += float(d.abs().sum().item())
        sq_sum += float((d * d).sum().item())
        cnt += int(d.numel())
    return {
        "force_mae": round(abs_sum / max(1, cnt), 5),
        "force_rmse": round(math.sqrt(sq_sum / max(1, cnt)), 5),
    }


def train_stateless_pmf(
    kind: str,
    size: str,
    mol: Dict[str, Any],
    device: torch.device,
    layer0: Optional[cm.HarmonicCovEnergy0] = None,
    seed: int = 42,
    lr: float = 1e-3,
    steps: int = 1800,
    batch_size: int = 32,
    grad_clip: float = 1.0,
    train_idx: Optional[np.ndarray] = None,
) -> Tuple[HeavyStatelessPMF, Dict[str, Any]]:
    """Train conservative heavy-atom PMF (Stage 1a static MS-CG force matching on exact unified train_idx)."""
    cm.seed_everything(seed)
    t0 = time.perf_counter()
    tr_idx = mol["train_idx"] if train_idx is None else np.asarray(train_idx, dtype=np.int64)
    if layer0 is None:
        layer0, _ = cm.fit_harmonic_cov_energy0(
            mol, device=device, steps=800, lr=0.1, seed=seed, train_idx=tr_idx
        )

    pmf = HeavyStatelessPMF(kind=kind, r_cut=mol["r_cut"], layer0=layer0, size=size).to(device)
    zero_ln_ok, found_norms = cm.audit_zero_ln(pmf)
    pcounts = cm.count_params(pmf)

    R_tr = torch.tensor(mol["R_all"][tr_idx], dtype=torch.float32, device=device)
    F_tr_raw = mol["F_all"][tr_idx]
    F_tr = torch.tensor(F_tr_raw - F_tr_raw.mean(axis=1, keepdims=True), dtype=torch.float32, device=device)
    z_idx = torch.tensor(mol["z_idx"], dtype=torch.long, device=device)
    N_tr = len(tr_idx)

    opt = torch.optim.AdamW(cm.make_adamw_param_groups(pmf, lr=lr, weight_decay=1e-4))
    warmup = max(1, min(80, steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    ema = cm.ModelEMA(pmf, decay=0.995)
    rng = np.random.default_rng(seed + 2000)
    nan_steps = 0
    n_skipped_nonfinite = 0

    pmf.train()
    for _ in range(1, steps + 1):
        b_idx = rng.integers(0, N_tr, size=min(batch_size, N_tr))
        R_b = R_tr[b_idx].detach().requires_grad_(True)
        F_b = F_tr[b_idx]
        opt.zero_grad(set_to_none=True)
        _, F_p = pmf.energy_and_forces(R_b, z_idx, create_graph=True)
        loss = F.mse_loss(F_p, F_b)
        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            nan_steps += 1
            n_skipped_nonfinite += 1
            continue
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(pmf.parameters(), grad_clip)
        if not torch.isfinite(grad_norm):
            opt.zero_grad(set_to_none=True)
            n_skipped_nonfinite += 1
            continue
        opt.step()
        sched.step()
        ema.update(pmf)

    val_raw = eval_pmf_force_mae(pmf, mol, mol["val_idx"], device)
    backup = ema.apply_to(pmf)
    val_ema = eval_pmf_force_mae(pmf, mol, mol["val_idx"], device)
    if val_ema["force_mae"] <= val_raw["force_mae"]:
        selected = "ema"
        val_best = val_ema
    else:
        ema.restore(pmf, backup)
        selected = "raw"
        val_best = val_raw

    train_sec = time.perf_counter() - t0
    return pmf, {
        "kind": kind,
        "size": size,
        "seed": seed,
        "lr": lr,
        "steps": steps,
        "n_unique_train_frames": int(N_tr),
        "params": pcounts,
        "zero_ln_ok": zero_ln_ok,
        "found_norms": found_norms,
        "nan_steps": nan_steps,
        "n_skipped_nonfinite": n_skipped_nonfinite,
        "val_force_mae": val_best["force_mae"],
        "val_force_rmse": val_best["force_rmse"],
        "selected_weights": selected,
        "train_sec": round(train_sec, 3),
    }


def _eval_cand2_windows(
    model: nn.Module,
    win: Dict[str, Any],
    mol: Dict[str, Any],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, float]:
    """Evaluate 16-step rollout position RMSE and force MAE on held-out windows (for PMF or MZ)."""
    model.eval()
    is_mz = isinstance(model, MoriZwanzigMemoryForce)
    z_idx = torch.tensor(mol["z_idx"], dtype=torch.long, device=device)
    masses = torch.tensor(mol["masses"], dtype=torch.float32, device=device).view(1, mol["A"], 1)
    inv_m = cm.KCAL_CONV / masses
    dt = mol["dt_fs"]
    R_all = win["R"]
    V_all = win["V"]
    F_all = win["F"]
    H = R_all.shape[1] - 1

    pos_sq = 0.0
    pos_cnt = 0
    f_abs = 0.0
    f_cnt = 0

    for b0 in range(0, len(R_all), batch_size):
        b1 = min(len(R_all), b0 + batch_size)
        Rt = torch.tensor(R_all[b0:b1], dtype=torch.float32, device=device)
        Vt = torch.tensor(V_all[b0:b1], dtype=torch.float32, device=device)
        Ft = torch.tensor(F_all[b0:b1], dtype=torch.float32, device=device)
        Ft_zn = Ft - Ft.mean(dim=2, keepdim=True)

        R = Rt[:, 0].clone()
        V = Vt[:, 0].clone()
        if is_mz:
            assert isinstance(model, MoriZwanzigMemoryForce)
            state = model.init_state(R, z_idx)
            F_tot, _, _, state = model.total_force_step(R, z_idx, state, detach_pmf_from_R=True)
        else:
            assert isinstance(model, HeavyStatelessPMF)
            state = None
            _, F_tot = model.energy_and_forces(R.detach().requires_grad_(True), z_idx, create_graph=False)
            F_tot = F_tot.detach()
        a = F_tot * inv_m

        for t in range(H):
            dF = (F_tot.detach() - Ft_zn[:, t])
            f_abs += float(dF.abs().sum().item())
            f_cnt += int(dF.numel())

            V_half = V + 0.5 * dt * a
            R = R + dt * V_half
            if is_mz:
                assert isinstance(model, MoriZwanzigMemoryForce)
                F_tot, _, _, state = model.total_force_step(R, z_idx, state, detach_pmf_from_R=True)
            else:
                assert isinstance(model, HeavyStatelessPMF)
                _, F_tot = model.energy_and_forces(R.detach().requires_grad_(True), z_idx, create_graph=False)
                F_tot = F_tot.detach()
            a = F_tot * inv_m
            V = V_half + 0.5 * dt * a

            R_c = R - (R * masses).sum(dim=1, keepdim=True) / masses.sum()
            Rt_c = Rt[:, t + 1] - (Rt[:, t + 1] * masses).sum(dim=1, keepdim=True) / masses.sum()
            diff = (R_c.detach() - Rt_c)
            pos_sq += float((diff * diff).sum().item())
            pos_cnt += int(diff.numel())

    return {
        "win16_pos_rmse_A": round(math.sqrt(pos_sq / max(1, pos_cnt)) * math.sqrt(3.0), 5),
        "win16_force_mae": round(f_abs / max(1, f_cnt), 5),
    }


def _eval_mz_windows(
    model: MoriZwanzigMemoryForce,
    win: Dict[str, Any],
    mol: Dict[str, Any],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, float]:
    return _eval_cand2_windows(model, win, mol, device, batch_size=batch_size)


def train_stateless_pmf_rollout(
    pmf: HeavyStatelessPMF,
    mol: Dict[str, Any],
    unified: Dict[str, Any],
    device: torch.device,
    seed: int = 42,
    lr: float = 3e-4,
    steps: int = 1500,
    batch_size: int = 16,
    grad_clip: float = 1.0,
) -> Tuple[HeavyStatelessPMF, Dict[str, Any]]:
    """Stage 1b: 16-step Verlet rollout fine-tuning of stateless PMF on EXACT SAME unified train_windows.

    Matches Stage 2 mz_* training budget, exact BPTT, exact loss weights (1000*pos + 50000*vel + 0.01*f),
    and exact validation selection (win16_pos_rmse_A on win_va).
    """
    cm.seed_everything(seed + 500)
    t0 = time.perf_counter()
    model = copy.deepcopy(pmf).to(device)
    win_tr = unified["win_tr"]
    win_va = unified["win_va"]
    horizon_steps = int(unified["horizon_steps"])

    val_before = _eval_cand2_windows(model, win_va, mol, device)

    R_tr = torch.tensor(win_tr["R"], dtype=torch.float32, device=device)
    V_tr = torch.tensor(win_tr["V"], dtype=torch.float32, device=device)
    F_tr = torch.tensor(win_tr["F"], dtype=torch.float32, device=device)
    F_tr_zn = F_tr - F_tr.mean(dim=2, keepdim=True)
    N_win = len(R_tr)

    z_idx = torch.tensor(mol["z_idx"], dtype=torch.long, device=device)
    masses = torch.tensor(mol["masses"], dtype=torch.float32, device=device).view(1, mol["A"], 1)
    m_sum = masses.sum()
    inv_m = cm.KCAL_CONV / masses
    dt = mol["dt_fs"]

    opt = torch.optim.AdamW(cm.make_adamw_param_groups(model, lr=lr, weight_decay=1e-4))
    warmup = max(1, min(80, steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    ema = cm.ModelEMA(model, decay=0.995)
    rng = np.random.default_rng(seed + 3000)
    nan_steps = 0
    n_skipped_nonfinite = 0
    loss_hist: List[float] = []

    model.train()
    for step in range(1, steps + 1):
        b_idx = rng.integers(0, N_win, size=min(batch_size, N_win))
        Rb = R_tr[b_idx]
        Vb = V_tr[b_idx]
        Fb = F_tr_zn[b_idx]

        opt.zero_grad(set_to_none=True)
        R = Rb[:, 0].detach().requires_grad_(True)
        V = Vb[:, 0]
        _, F_tot = model.energy_and_forces(R, z_idx, create_graph=True)
        a = F_tot * inv_m

        loss_pos = torch.tensor(0.0, device=device)
        loss_vel = torch.tensor(0.0, device=device)
        loss_f = F.mse_loss(F_tot, Fb[:, 0])

        for t in range(horizon_steps):
            V_half = V + 0.5 * dt * a
            R = R + dt * V_half
            _, F_tot = model.energy_and_forces(R, z_idx, create_graph=True)
            a = F_tot * inv_m
            V = V_half + 0.5 * dt * a

            R_c = R - (R * masses).sum(dim=1, keepdim=True) / m_sum
            Rt_c = Rb[:, t + 1] - (Rb[:, t + 1] * masses).sum(dim=1, keepdim=True) / m_sum
            loss_pos = loss_pos + F.mse_loss(R_c, Rt_c)
            loss_vel = loss_vel + F.mse_loss(V, Vb[:, t + 1])
            loss_f = loss_f + F.mse_loss(F_tot, Fb[:, t + 1])

        loss_pos = loss_pos / float(horizon_steps)
        loss_vel = loss_vel / float(horizon_steps)
        loss_f = loss_f / float(horizon_steps + 1)
        loss = 1000.0 * loss_pos + 50000.0 * loss_vel + 0.01 * loss_f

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

    val_raw = _eval_cand2_windows(model, win_va, mol, device)
    backup = ema.apply_to(model)
    val_ema = _eval_cand2_windows(model, win_va, mol, device)
    if val_ema["win16_pos_rmse_A"] <= val_raw["win16_pos_rmse_A"]:
        selected = "ema"
        val_best = val_ema
    else:
        ema.restore(model, backup)
        selected = "raw"
        val_best = val_raw

    train_sec = time.perf_counter() - t0
    return model, {
        "stage": "stage1b_rollout_finetune",
        "lr_rollout": lr,
        "steps_rollout": steps,
        "horizon_steps": horizon_steps,
        "n_train_windows": int(unified["n_train_windows"]),
        "n_unique_train_frames": int(unified["n_unique_train_frames"]),
        "nan_steps": nan_steps,
        "n_skipped_nonfinite": n_skipped_nonfinite,
        "val_before_win16_pos_rmse_A": val_before["win16_pos_rmse_A"],
        "val_best_win16_pos_rmse_A": val_best["win16_pos_rmse_A"],
        "val_best_win16_force_mae": val_best["win16_force_mae"],
        "selected_weights": selected,
        "loss_trace": loss_hist,
        "train_sec": round(train_sec, 3),
        "ms_per_train_step": round(1000.0 * train_sec / max(1, steps), 3),
    }


def train_mz_memory_model(
    arch: str,
    mol: Dict[str, Any],
    pmf_base: HeavyStatelessPMF,
    device: torch.device,
    seed: int = 42,
    lr: float = 1e-3,
    steps: int = 1500,
    batch_size: int = 16,
    horizon_steps: int = 16,
    n_train_windows: int = CAND2_DEFAULT_TRAIN_WINDOWS,
    grad_clip: float = 1.0,
    unified: Optional[Dict[str, Any]] = None,
    detach_pmf_from_R: bool = False,
) -> Tuple[MoriZwanzigMemoryForce, Dict[str, Any]]:
    """Train Stage 2 Mori-Zwanzig residual force (exact BPTT through frozen pmf_base on unified windows)."""
    cm.seed_everything(seed)
    t0 = time.perf_counter()

    model = MoriZwanzigMemoryForce(arch=arch, r_cut=mol["r_cut"], pmf_base=pmf_base).to(device)
    zero_ln_ok, found_norms = cm.audit_zero_ln(model)
    pcounts = cm.count_params(model, exclude_prefixes=("pmf_base",))
    p_total_all = cm.count_params(model, exclude_prefixes=("pmf_base.layer0",))

    if unified is None:
        unified = build_cand2_unified_train_data(
            mol, horizon_steps=horizon_steps, n_train_windows=n_train_windows
        )
    win_tr = unified["win_tr"]
    win_va = unified["win_va"]
    horizon_steps = int(unified["horizon_steps"])

    R_tr = torch.tensor(win_tr["R"], dtype=torch.float32, device=device)
    V_tr = torch.tensor(win_tr["V"], dtype=torch.float32, device=device)
    F_tr = torch.tensor(win_tr["F"], dtype=torch.float32, device=device)
    F_tr_zn = F_tr - F_tr.mean(dim=2, keepdim=True)
    N_win = len(R_tr)

    z_idx = torch.tensor(mol["z_idx"], dtype=torch.long, device=device)
    masses = torch.tensor(mol["masses"], dtype=torch.float32, device=device).view(1, mol["A"], 1)
    m_sum = masses.sum()
    inv_m = cm.KCAL_CONV / masses
    dt = mol["dt_fs"]

    opt = torch.optim.AdamW(cm.make_adamw_param_groups(model, lr=lr, weight_decay=1e-4))
    warmup = max(1, min(80, steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    ema = cm.ModelEMA(model, decay=0.995)
    rng = np.random.default_rng(seed + 3000)
    nan_steps = 0
    n_skipped_nonfinite = 0
    loss_hist: List[float] = []

    model.train()
    for step in range(1, steps + 1):
        b_idx = rng.integers(0, N_win, size=min(batch_size, N_win))
        Rb = R_tr[b_idx]  # [B, H+1, A, 3]
        Vb = V_tr[b_idx]
        Fb = F_tr_zn[b_idx]

        opt.zero_grad(set_to_none=True)
        R = Rb[:, 0]
        V = Vb[:, 0]
        state = model.init_state(R, z_idx)
        # At t=0, R_0 is constant (R.requires_grad=False), so create_graph_pmf automatically False
        F_tot, _, _, state = model.total_force_step(
            R, z_idx, state, detach_pmf_from_R=detach_pmf_from_R
        )
        a = F_tot * inv_m

        loss_pos = torch.tensor(0.0, device=device)
        loss_vel = torch.tensor(0.0, device=device)
        loss_f = F.mse_loss(F_tot, Fb[:, 0])

        for t in range(horizon_steps):
            V_half = V + 0.5 * dt * a
            R = R + dt * V_half
            # At t>=1, R depends on memory params (R.requires_grad=True) -> exact BPTT through frozen pmf_base!
            F_tot, _, _, state = model.total_force_step(
                R, z_idx, state, detach_pmf_from_R=detach_pmf_from_R
            )
            a = F_tot * inv_m
            V = V_half + 0.5 * dt * a

            R_c = R - (R * masses).sum(dim=1, keepdim=True) / m_sum
            Rt_c = Rb[:, t + 1] - (Rb[:, t + 1] * masses).sum(dim=1, keepdim=True) / m_sum
            loss_pos = loss_pos + F.mse_loss(R_c, Rt_c)
            loss_vel = loss_vel + F.mse_loss(V, Vb[:, t + 1])
            loss_f = loss_f + F.mse_loss(F_tot, Fb[:, t + 1])

        loss_pos = loss_pos / float(horizon_steps)
        loss_vel = loss_vel / float(horizon_steps)
        loss_f = loss_f / float(horizon_steps + 1)
        loss = 1000.0 * loss_pos + 50000.0 * loss_vel + 0.01 * loss_f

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

    # Select raw vs EMA strictly on validation 16-step rollout RMSE
    val_raw = _eval_cand2_windows(model, win_va, mol, device)
    backup = ema.apply_to(model)
    val_ema = _eval_cand2_windows(model, win_va, mol, device)
    if val_ema["win16_pos_rmse_A"] <= val_raw["win16_pos_rmse_A"]:
        selected = "ema"
        val_best = val_ema
    else:
        ema.restore(model, backup)
        selected = "raw"
        val_best = val_raw

    train_sec = time.perf_counter() - t0
    return model, {
        "arch": arch,
        "is_markov": bool(model.is_markov),
        "detach_pmf_from_R": bool(detach_pmf_from_R),
        "seed": seed,
        "lr": lr,
        "steps": steps,
        "horizon_steps": horizon_steps,
        "n_train_windows": int(unified["n_train_windows"]),
        "n_unique_train_frames": int(unified["n_unique_train_frames"]),
        "params_memory_only": pcounts["neural"],
        "params_total_neural": p_total_all["neural"],
        "params_total_with_layer0": p_total_all["total"],
        "zero_ln_ok": zero_ln_ok,
        "found_norms": found_norms,
        "nan_steps": nan_steps,
        "n_skipped_nonfinite": n_skipped_nonfinite,
        "val_best_win16_pos_rmse_A": val_best["win16_pos_rmse_A"],
        "val_best_win16_force_mae": val_best["win16_force_mae"],
        "selected_weights": selected,
        "loss_trace": loss_hist,
        "train_sec": round(train_sec, 3),
        "ms_per_train_step": round(1000.0 * train_sec / max(1, steps), 3),
    }


# ==============================================================================
# 4. Evaluation at 1.0 ps AND 5.0 ps (Heavy-Atom Rollouts + VACF + AT-AT WC)
# ==============================================================================

def evaluate_cand2_rollout(
    model: nn.Module,
    arch: str,
    mol: Dict[str, Any],
    device: torch.device,
    seed: int = 42,
    n_rollouts: int = 20,
    horizons_ps: Tuple[float, ...] = (1.0, 5.0),
    force_dtype: torch.dtype = torch.float64,
    save_traj_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run FP64 Velocity Verlet heavy-atom rollouts at 1.0 ps & 5.0 ps."""
    dt_fs = mol["dt_fs"]
    max_ps = max(horizons_ps)
    max_steps = int(round((max_ps * 1000.0) / dt_fs))
    win = cm.sample_rollout_windows(mol, split="test", horizon_steps=max_steps, n_rollouts=n_rollouts)
    z_idx = torch.tensor(mol["z_idx"], dtype=torch.long, device=device)

    roll_model = copy.deepcopy(model).to(device=device, dtype=force_dtype)
    roll_model.eval()
    is_mz = isinstance(roll_model, MoriZwanzigMemoryForce)

    t0 = time.perf_counter()

    # Track memory state norm ||h_T|| / ||h_16|| cleanly across steps (batch-safe)
    h_norms_ref: List[float] = []
    h_norms_end: List[float] = []
    step_counter = [0]

    if not is_mz:
        assert isinstance(roll_model, HeavyStatelessPMF)

        def _force_fn(R_fp64: Tensor, state: Optional[Any]) -> Tuple[Tensor, Optional[Tensor], Optional[Any]]:
            R_in = R_fp64.to(dtype=force_dtype).detach().requires_grad_(True)
            E_p, F_p = roll_model.energy_and_forces(R_in, z_idx, create_graph=False)
            F64 = F_p.detach().to(dtype=torch.float64)
            if force_dtype != torch.float64:
                F64 = F64 - F64.mean(dim=1, keepdim=True)
            return F64, E_p.detach().to(dtype=torch.float64), None

        init_fn = None
    else:
        assert isinstance(roll_model, MoriZwanzigMemoryForce)

        def _init_fn(R0_fp64: Tensor) -> Any:
            step_counter[0] = 0
            with torch.no_grad():
                return roll_model.init_state(R0_fp64.to(dtype=force_dtype), z_idx)

        def _force_fn(R_fp64: Tensor, state: Optional[Any]) -> Tuple[Tensor, Optional[Tensor], Optional[Any]]:
            R_in = R_fp64.to(dtype=force_dtype).detach()
            R_pmf = R_in.detach().requires_grad_(True)
            _, F_pmf = roll_model.pmf_base.energy_and_forces(R_pmf, z_idx, create_graph=False)
            with torch.no_grad():
                F_mem, next_state = roll_model.memory_force_step(R_in, z_idx, state)
            F64 = (F_pmf.detach() + F_mem.detach()).to(dtype=torch.float64)
            if force_dtype != torch.float64:
                F64 = F64 - F64.mean(dim=1, keepdim=True)
            return F64, None, next_state

        init_fn = _init_fn

    def _wrapped_force_fn(R_fp64: Tensor, state: Optional[Any]) -> Tuple[Tensor, Optional[Tensor], Optional[Any]]:
        F64, Ep, nxt = _force_fn(R_fp64, state)
        if is_mz and isinstance(nxt, tuple) and isinstance(nxt[0], Tensor):
            step_counter[0] += 1
            n_val = float(nxt[0].detach().float().norm(dim=-1).mean().item())
            if step_counter[0] == 16:
                h_norms_ref.append(n_val)
            if step_counter[0] == max_steps + 1:
                h_norms_end.append(n_val)
        return F64, Ep, nxt

    roll = cm.verlet_nve_rollout(
        force_fn=_wrapped_force_fn,
        R0=win["R"][:, 0],
        V0=win["V"][:, 0],
        masses=mol["masses"],
        dt_fs=dt_fs,
        n_steps=max_steps,
        device=device,
        init_state_fn=init_fn,
        batch_size=n_rollouts,
        record_stride=1,
    )
    roll_sec = time.perf_counter() - t0
    if h_norms_ref and h_norms_end:
        roll["h_norm_ratio"] = round(float(np.mean(h_norms_end) / max(1e-12, float(np.mean(h_norms_ref)))), 5)

    out: Dict[str, Any] = {
        "rollout_sec": round(roll_sec, 3),
        "force_dtype": str(force_dtype),
        "h_norm_ratio_end_over_16": roll["h_norm_ratio"],
    }
    for h_ps in horizons_ps:
        h_steps = int(round((h_ps * 1000.0) / dt_fs))
        sub_roll = {
            "R": roll["R"][:, : h_steps + 1],
            "V": roll["V"][:, : h_steps + 1],
            "KE": roll["KE"][:, : h_steps + 1],
            "E_pot": roll["E_pot"][:, : h_steps + 1] if roll["E_pot"] is not None else None,
            "h_norm_ratio": roll["h_norm_ratio"],
        }
        out[f"{h_ps:.1f}ps"] = cm.evaluate_md_rollout(
            sub_roll, win["R"][:, : h_steps + 1], win["V"][:, : h_steps + 1], mol, record_stride=1
        )

    if save_traj_dir is not None and seed == 42:
        save_traj_dir.mkdir(parents=True, exist_ok=True)
        stride_save = max(1, max_steps // 1000)
        traj_path = save_traj_dir / f"traj_cand2_{mol['molecule']}_{arch}_s{seed}.npz"
        np.savez_compressed(
            traj_path,
            R_pred=roll["R"][:, ::stride_save].astype(np.float32),
            V_pred=roll["V"][:, ::stride_save].astype(np.float32),
            R_true=win["R"][:, ::stride_save].astype(np.float32),
            KE_pred=roll["KE"][:, ::stride_save].astype(np.float64),
            starts=win["starts"],
            dt_fs=dt_fs,
            stride_save=stride_save,
            z=mol["z"],
        )

    return out


# ==============================================================================
# 5. Fair Per-(Molecule, Arch) Validation LR Sweep (seed=42, incl. pmf_base!)
# ==============================================================================

def run_hp_sweep_cand2(
    device: torch.device,
    molecule: str = "ac_ala3_nhme",
    steps_pmf: int = 1200,
    steps_mz: int = 1000,
    lrs: Tuple[float, ...] = (3e-3, 1e-3, 3e-4),
    out_dir: Path = OUT_DIR,
) -> Dict[str, Any]:
    mol = cm.load_molecule_dataset(molecule, heavy_only=True)
    unified = build_cand2_unified_train_data(mol, horizon_steps=16, n_train_windows=CAND2_DEFAULT_TRAIN_WINDOWS)
    tr_idx = unified["unique_train_idx"]
    layer0, _ = cm.fit_harmonic_cov_energy0(mol, device=device, steps=800, lr=0.1, seed=42, train_idx=tr_idx)

    sweep_out: Dict[str, Any] = {
        "molecule": molecule,
        "seed": 42,
        "n_train_windows": unified["n_train_windows"],
        "n_unique_train_frames": unified["n_unique_train_frames"],
        "models": {},
    }

    # 1. Sweep shared pmf_base (base24k) LR strictly on val!
    base_trials = []
    best_base_lr = lrs[1] if len(lrs) > 1 else lrs[0]
    best_base_val = float("inf")
    best_base_any_lr, best_base_any_val = best_base_lr, float("inf")
    best_pmf_base: Optional[HeavyStatelessPMF] = None
    best_pmf_base_info: Dict[str, Any] = {}
    for lr in lrs:
        cand_pmf, info = train_stateless_pmf(
            kind="egnn", size="base24k", mol=mol, device=device, layer0=layer0,
            seed=42, lr=lr, steps=steps_pmf, train_idx=tr_idx,
        )
        v = float(info["val_force_mae"])
        n_skip = int(info["n_skipped_nonfinite"])
        base_trials.append({
            "lr": lr, "val_force_mae": v, "nan_steps": info["nan_steps"],
            "n_skipped_nonfinite": n_skip, "train_sec": info["train_sec"],
        })
        if math.isfinite(v) and v < best_base_any_val:
            best_base_any_val, best_base_any_lr = v, lr
            if best_pmf_base is None:
                best_pmf_base, best_pmf_base_info = cand_pmf, info
        if math.isfinite(v) and n_skip == 0 and v < best_base_val:
            best_base_val, best_base_lr = v, lr
            best_pmf_base, best_pmf_base_info = cand_pmf, info
    if not math.isfinite(best_base_val):
        best_base_lr, best_base_val = best_base_any_lr, best_base_any_val
    assert best_pmf_base is not None
    sweep_out["models"]["pmf_base"] = {
        "best_lr": best_base_lr, "best_val_metric": best_base_val, "trials": base_trials,
    }
    sweep_out["pmf_base_info"] = best_pmf_base_info
    print(f"[HP SWEEP CAND2 | {molecule}] {'pmf_base':22s}: best_lr={best_base_lr:.1e}, val_F_MAE={best_base_val:.4f}")

    # 2. Stateless PMFs: sweep Stage 1a static LR on val_idx, then Stage 1b rollout LR on win_va
    for arch, kind in [("pmf_egnn_stateless", "egnn"), ("pmf_schnet_stateless", "schnet")]:
        trials_1a = []
        best_lr_1a = lrs[1] if len(lrs) > 1 else lrs[0]
        best_val_1a = float("inf")
        best_any_lr_1a, best_any_val_1a = best_lr_1a, float("inf")
        best_pmf_1a: Optional[HeavyStatelessPMF] = None
        for lr in lrs:
            cand_pmf, info = train_stateless_pmf(
                kind=kind, size="full48k", mol=mol, device=device, layer0=layer0,
                seed=42, lr=lr, steps=steps_pmf, train_idx=tr_idx,
            )
            v = float(info["val_force_mae"])
            n_skip = int(info["n_skipped_nonfinite"])
            trials_1a.append({
                "lr": lr, "val_force_mae": v, "nan_steps": info["nan_steps"],
                "n_skipped_nonfinite": n_skip, "train_sec": info["train_sec"],
            })
            if math.isfinite(v) and v < best_any_val_1a:
                best_any_val_1a, best_any_lr_1a = v, lr
                if best_pmf_1a is None:
                    best_pmf_1a = cand_pmf
            if math.isfinite(v) and n_skip == 0 and v < best_val_1a:
                best_val_1a, best_lr_1a = v, lr
                best_pmf_1a = cand_pmf
        if not math.isfinite(best_val_1a):
            best_lr_1a, best_val_1a = best_any_lr_1a, best_any_val_1a
        assert best_pmf_1a is not None

        trials_1b = []
        best_lr_1b = lrs[2] if len(lrs) > 2 else lrs[-1]
        best_val_1b = float("inf")
        best_any_lr_1b, best_any_val_1b = best_lr_1b, float("inf")
        for lr_r in lrs:
            _, info_r = train_stateless_pmf_rollout(
                pmf=best_pmf_1a, mol=mol, unified=unified, device=device,
                seed=42, lr=lr_r, steps=steps_mz,
            )
            vr = float(info_r["val_best_win16_pos_rmse_A"])
            n_skip = int(info_r["n_skipped_nonfinite"])
            trials_1b.append({
                "lr": lr_r,
                "val_win16_pos_rmse_A": vr,
                "val_win16_force_mae": info_r["val_best_win16_force_mae"],
                "nan_steps": info_r["nan_steps"],
                "n_skipped_nonfinite": n_skip,
                "train_sec": info_r["train_sec"],
            })
            if math.isfinite(vr) and vr < best_any_val_1b:
                best_any_val_1b, best_any_lr_1b = vr, lr_r
            if math.isfinite(vr) and n_skip == 0 and vr < best_val_1b:
                best_val_1b, best_lr_1b = vr, lr_r
        if not math.isfinite(best_val_1b):
            best_lr_1b, best_val_1b = best_any_lr_1b, best_any_val_1b

        sweep_out["models"][arch] = {
            "best_lr": best_lr_1a,
            "best_lr_rollout": best_lr_1b,
            "best_val_metric_stage1a": best_val_1a,
            "best_val_metric": best_val_1b,
            "trials_stage1a": trials_1a,
            "trials_stage1b": trials_1b,
        }
        print(
            f"[HP SWEEP CAND2 | {molecule}] {arch:22s}: best_lr1a={best_lr_1a:.1e} (F={best_val_1a:.4f}) "
            f"| best_lr1b={best_lr_1b:.1e} (pos16={best_val_1b:.5f})"
        )

    # 3. Stage 2 MZ models (incl. mz_markov_stateless)
    for arch in CAND2_MZ_MODELS:
        trials = []
        best_lr = lrs[1] if len(lrs) > 1 else lrs[0]
        best_val = float("inf")
        best_any_lr, best_any_val = best_lr, float("inf")
        for lr in lrs:
            _, info = train_mz_memory_model(
                arch=arch, mol=mol, pmf_base=best_pmf_base, device=device,
                seed=42, lr=lr, steps=steps_mz, unified=unified, detach_pmf_from_R=False,
            )
            v = float(info["val_best_win16_pos_rmse_A"])
            n_skip = int(info["n_skipped_nonfinite"])
            trials.append({
                "lr": lr,
                "val_win16_pos_rmse_A": v,
                "val_win16_force_mae": info["val_best_win16_force_mae"],
                "nan_steps": info["nan_steps"],
                "n_skipped_nonfinite": n_skip,
                "train_sec": info["train_sec"],
            })
            if math.isfinite(v) and v < best_any_val:
                best_any_val, best_any_lr = v, lr
            if math.isfinite(v) and n_skip == 0 and v < best_val:
                best_val, best_lr = v, lr
        if not math.isfinite(best_val):
            best_lr, best_val = best_any_lr, best_any_val
        sweep_out["models"][arch] = {"best_lr": best_lr, "best_val_metric": best_val, "trials": trials}
        print(f"[HP SWEEP CAND2 | {molecule}] {arch:22s}: best_lr={best_lr:.1e}, val_pos16_RMSE={best_val:.5f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    mol_path = out_dir / f"hp_sweep_cand2_{molecule}.json"
    mol_path.write_text(json.dumps(sweep_out, indent=2))

    reg_path = out_dir / "hp_sweep_cand2.json"
    reg: Dict[str, Any] = json.loads(reg_path.read_text()) if reg_path.exists() else {"by_molecule": {}}
    if "by_molecule" not in reg:
        reg["by_molecule"] = {}
    reg["by_molecule"][molecule] = sweep_out
    reg_path.write_text(json.dumps(reg, indent=2))
    return sweep_out


def _lookup_cand2_lr(out_dir: Path, molecule: str, arch: str, key: str = "best_lr", default: float = 1e-3) -> float:
    mol_hp = out_dir / f"hp_sweep_cand2_{molecule}.json"
    if mol_hp.exists():
        hp = json.loads(mol_hp.read_text())
        if arch in hp.get("models", {}) and key in hp["models"][arch]:
            return float(hp["models"][arch][key])
    reg_hp = out_dir / "hp_sweep_cand2.json"
    if reg_hp.exists():
        reg = json.loads(reg_hp.read_text())
        mol_entry = reg.get("by_molecule", {}).get(molecule, {})
        if arch in mol_entry.get("models", {}) and key in mol_entry["models"][arch]:
            return float(mol_entry["models"][arch][key])
    return default


# ==============================================================================
# 6. CLI Entrypoint
# ==============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="Candidate 2: Coarse-Grained Heavy-Atom Mori-Zwanzig Dynamics")
    p.add_argument("--mode", choices=["train_eval", "sweep_hp"], default="train_eval")
    p.add_argument("--molecule", choices=list(CAND2_MOLECULES) + ["all"], default="ac_ala3_nhme")
    p.add_argument("--arch", choices=CAND2_MODELS, default="mz_cayley_elsasser")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lr-rollout", type=float, default=None, help="Stage 1b rollout LR for stateless PMFs")
    p.add_argument("--steps-pmf", type=int, default=1800)
    p.add_argument("--steps-mz", type=int, default=1500)
    p.add_argument("--n-train-windows", type=int, default=CAND2_DEFAULT_TRAIN_WINDOWS)
    p.add_argument("--n-rollouts", type=int, default=20)
    p.add_argument("--rollout-dtype", choices=["float64", "float32"], default="float64")
    p.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "sweep_hp":
        mols = list(CAND2_MOLECULES) if args.molecule == "all" else [args.molecule]
        for mname in mols:
            run_hp_sweep_cand2(
                device=device, molecule=mname, steps_pmf=args.steps_pmf,
                steps_mz=args.steps_mz, out_dir=out_dir,
            )
        return

    if args.molecule == "all":
        raise ValueError("--molecule all is supported only with --mode sweep_hp")

    lr = args.lr if args.lr is not None else _lookup_cand2_lr(out_dir, args.molecule, args.arch, "best_lr", 1e-3)
    mol = cm.load_molecule_dataset(args.molecule, heavy_only=True)
    unified = build_cand2_unified_train_data(
        mol, horizon_steps=16, n_train_windows=args.n_train_windows
    )
    tr_idx = unified["unique_train_idx"]
    layer0, l0_stats = cm.fit_harmonic_cov_energy0(
        mol, device=device, steps=800, lr=0.1, seed=args.seed, train_idx=tr_idx
    )

    if args.arch in CAND2_STATELESS_MODELS:
        kind = "egnn" if args.arch == "pmf_egnn_stateless" else "schnet"
        lr_roll = (
            args.lr_rollout
            if args.lr_rollout is not None
            else _lookup_cand2_lr(out_dir, args.molecule, args.arch, "best_lr_rollout", 3e-4)
        )
        pmf_1a, info_1a = train_stateless_pmf(
            kind=kind, size="full48k", mol=mol, device=device, layer0=layer0,
            seed=args.seed, lr=lr, steps=args.steps_pmf, train_idx=tr_idx,
        )
        model, info_1b = train_stateless_pmf_rollout(
            pmf=pmf_1a, mol=mol, unified=unified, device=device,
            seed=args.seed, lr=lr_roll, steps=args.steps_mz,
        )
        train_info: Dict[str, Any] = {
            **info_1a,
            "stage1b": info_1b,
            "total_train_steps": int(args.steps_pmf + args.steps_mz),
            "n_train_windows": unified["n_train_windows"],
            "n_unique_train_frames": unified["n_unique_train_frames"],
            "n_skipped_nonfinite": int(info_1a["n_skipped_nonfinite"] + info_1b["n_skipped_nonfinite"]),
            "val_best_win16_pos_rmse_A": info_1b["val_best_win16_pos_rmse_A"],
        }
        base_info = None
    else:
        # Cache shared frozen E_PMF_base per (molecule, seed) using tuned per-molecule pmf_base LR!
        base_lr = _lookup_cand2_lr(out_dir, args.molecule, "pmf_base", "best_lr", 1e-3)
        base_ckpt = out_dir / f"pmf_base_{args.molecule}_s{args.seed}.pt"
        if base_ckpt.exists():
            pmf_base = HeavyStatelessPMF(kind="egnn", r_cut=mol["r_cut"], layer0=layer0, size="base24k").to(device)
            ck = torch.load(base_ckpt, map_location=device, weights_only=False)
            pmf_base.load_state_dict(ck["state_dict"])
            base_info = ck["info"]
        else:
            pmf_base, base_info = train_stateless_pmf(
                kind="egnn", size="base24k", mol=mol, device=device, layer0=layer0,
                seed=args.seed, lr=base_lr, steps=args.steps_pmf, train_idx=tr_idx,
            )
            torch.save({"state_dict": pmf_base.state_dict(), "info": base_info}, base_ckpt)
        model, train_info = train_mz_memory_model(
            arch=args.arch, mol=mol, pmf_base=pmf_base, device=device,
            seed=args.seed, lr=lr, steps=args.steps_mz, unified=unified, detach_pmf_from_R=False,
        )
        train_info["total_train_steps"] = int(args.steps_pmf + args.steps_mz)

    f_dtype = torch.float64 if args.rollout_dtype == "float64" else torch.float32
    eval_info = evaluate_cand2_rollout(
        model=model, arch=args.arch, mol=mol, device=device, seed=args.seed,
        n_rollouts=args.n_rollouts, horizons_ps=(1.0, 5.0), force_dtype=f_dtype,
        save_traj_dir=out_dir / "trajectories",
    )

    res = {
        "molecule": args.molecule,
        "arch": args.arch,
        "seed": args.seed,
        "layer0_stats": l0_stats,
        "pmf_base_info": base_info,
        "train": train_info,
        "eval": eval_info,
    }
    out_file = out_dir / f"cand2_{args.molecule}_{args.arch}_s{args.seed}.json"
    out_file.write_text(json.dumps(res, indent=2))
    m5 = eval_info["5.0ps"]
    print(f"[CAND2 DONE] {out_file.name} | 5ps expl={m5['explosion_pct']}% | vacf_cos={m5['vacf_cos']} | ke_late={m5['ke_ratio_late']}")


if __name__ == "__main__":
    main()
