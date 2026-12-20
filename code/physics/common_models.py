#!/usr/bin/env python3
"""common_models.py: Shared physics-sound datasets, smooth C^infty molecular models,
Zero-LN Cayley SU(2) + Elsasser + SwiGLU backbone (NO Cl(1,2)), fair baselines,
FP64 symplectic Velocity Verlet integrator, and exact physical metrics for exp18.

Strict guarantees:
  - Chronological non-overlapping train/val/test splits with gap >= 2,000 frames.
  - Covalent topology (1-2 bonds + 1-3 geminal angles ONLY) inferred strictly from train frames.
  - Zero non-bonded springs in HarmonicCovEnergy0; exact F_0 = -grad_R E_0.
  - Zero LayerNorm/RMSNorm/BatchNorm/GroupNorm in all declared Zero-LN models.
  - Active final_norm (RMSNorm / DynamicTanh / Derf) before readout in all Transformer baselines.
  - Exact unit-RMS input scaling and res_scale = 0.25 residual initialization across looped baselines.
"""

from __future__ import annotations

import math
import os
import random
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ==============================================================================
# 1. Exact Physical Constants & Dataset Specifications
# ==============================================================================

KCAL_CONV: float = 4.184e-4  # a [A/fs^2] = F [kcal/(mol*A)] / m [amu] * KCAL_CONV
KB_KCAL: float = 0.001987204259  # Boltzmann constant [kcal/(mol*K)]

MASS_MAP: Dict[int, float] = {
    1: 1.00794,
    6: 12.0107,
    7: 14.0067,
    8: 15.9994,
}

COV_RADIUS: Dict[int, float] = {
    1: 0.31,
    6: 0.76,
    7: 0.71,
    8: 0.66,
}

Z_TO_IDX: Dict[int, int] = {1: 0, 6: 1, 7: 2, 8: 3}
NUM_ATOM_TYPES: int = 4

DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "uracil": {
        "path": os.path.join(os.environ.get("MD_DATA_DIR", "./data"), "md17_uracil.npz"),
        "dt_fs": 0.5,
        "r_cut": 6.0,
        "train_block": (0, 60000),
        "val_block": (62000, 82000),
        "test_block": (84000, 133770),
        "n_roll_default": 30,
    },
    "aspirin": {
        "path": os.path.join(os.environ.get("MD_DATA_DIR", "./data"), "md17_aspirin.npz"),
        "dt_fs": 0.5,
        "r_cut": 6.0,
        "train_block": (0, 100000),
        "val_block": (102000, 132000),
        "test_block": (134000, 211762),
        "n_roll_default": 30,
    },
    "ac_ala3_nhme": {
        "path": os.path.join(os.environ.get("MD_DATA_DIR", "./data"), "md22_Ac-Ala3-NHMe.npz"),
        "dt_fs": 1.0,
        "r_cut": 6.0,
        "train_block": (0, 45000),
        "val_block": (47000, 61000),
        "test_block": (63000, 85109),
        "n_roll_default": 20,
    },
    "at_at": {
        "path": os.path.join(os.environ.get("MD_DATA_DIR", "./data"), "md22_AT-AT.npz"),
        "dt_fs": 1.0,
        "r_cut": 8.0,
        "train_block": (0, 6000),
        "val_block": (8000, 11500),
        "test_block": (13500, 20001),
        "n_roll_default": 20,
    },
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# 2. Strict Chronological Dataset Loading & Covalent Topology (Train-Only)
# ==============================================================================

def _identify_topology(
    z_full: np.ndarray,
    d_med_full: np.ndarray,
    heavy_only: bool = False,
) -> Dict[str, Any]:
    """Identify 1-2 covalent bonds, 1-3 geminal angles, connected components, and AT-AT WC H-bonds.

    Computed STRICTLY from training-block frames. ZERO >= 1-4 or intermolecular edges in cov_edges.
    """
    A_full = len(z_full)
    is_bond_full = np.zeros((A_full, A_full), dtype=bool)
    for i in range(A_full):
        for j in range(i + 1, A_full):
            thresh = 1.25 * (COV_RADIUS[int(z_full[i])] + COV_RADIUS[int(z_full[j])])
            if d_med_full[i, j] < thresh:
                is_bond_full[i, j] = True
                is_bond_full[j, i] = True

    # Connected components on full graph
    seen = [False] * A_full
    comps_full: List[List[int]] = []
    for i in range(A_full):
        if not seen[i]:
            q = deque([i])
            seen[i] = True
            c: List[int] = []
            while q:
                u = q.popleft()
                c.append(u)
                for v in np.where(is_bond_full[u])[0]:
                    if not seen[v]:
                        seen[v] = True
                        q.append(int(v))
            comps_full.append(sorted(c))

    comp_of_full = {a: ci for ci, c in enumerate(comps_full) for a in c}

    # Watson-Crick H-bonds (inter-component N/O-H ... N/O with median d_HA < 2.5 A)
    hbonds_full: List[Dict[str, Any]] = []
    if len(comps_full) >= 2:
        for i in range(A_full):
            if int(z_full[i]) == 1:
                donors = [int(b) for b in np.where(is_bond_full[i])[0] if int(z_full[b]) in (7, 8)]
                if not donors:
                    continue
                don = donors[0]
                for j in range(A_full):
                    if comp_of_full[j] != comp_of_full[i] and int(z_full[j]) in (7, 8) and d_med_full[i, j] < 2.5:
                        hbonds_full.append({
                            "label": f"c{comp_of_full[i]}->c{comp_of_full[j]}_D{don}_H{i}_A{j}",
                            "donor_comp": comp_of_full[i],
                            "acc_comp": comp_of_full[j],
                            "donor": int(don),
                            "donor_z": int(z_full[don]),
                            "h": int(i),
                            "acc": int(j),
                            "acc_z": int(z_full[j]),
                            "d_ha_med_train": float(d_med_full[i, j]),
                            "d_da_med_train": float(d_med_full[don, j]),
                        })
        hbonds_full.sort(key=lambda x: (x["donor_comp"], x["acc_comp"], x["h"]))

    # Base-pair grouping of components
    bp_pairs: List[List[int]] = []
    if hbonds_full:
        n_c = len(comps_full)
        c_adj = [set() for _ in range(n_c)]
        for hb in hbonds_full:
            c_adj[hb["donor_comp"]].add(hb["acc_comp"])
            c_adj[hb["acc_comp"]].add(hb["donor_comp"])
        c_seen = [False] * n_c
        for ci in range(n_c):
            if not c_seen[ci]:
                q = deque([ci])
                c_seen[ci] = True
                grp: List[int] = []
                while q:
                    u = q.popleft()
                    grp.append(u)
                    for v in c_adj[u]:
                        if not c_seen[v]:
                            c_seen[v] = True
                            q.append(v)
                bp_pairs.append(sorted(grp))

    if not heavy_only:
        z = z_full
        d_med = d_med_full
        is_bond = is_bond_full
        comps = [
            {
                "id": ci,
                "atoms": c,
                "size": len(c),
                "elements": {int(k): int(v) for k, v in zip(*np.unique(z[c], return_counts=True))},
            }
            for ci, c in enumerate(comps_full)
        ]
        hbonds = hbonds_full
    else:
        heavy_mask = z_full > 1
        heavy_indices = np.where(heavy_mask)[0]
        full_to_heavy = {int(orig): int(new) for new, orig in enumerate(heavy_indices)}
        z = z_full[heavy_mask]
        d_med = d_med_full[np.ix_(heavy_mask, heavy_mask)]
        is_bond = is_bond_full[np.ix_(heavy_mask, heavy_mask)]
        comps = []
        for ci, c in enumerate(comps_full):
            hc = sorted(full_to_heavy[a] for a in c if a in full_to_heavy)
            comps.append({
                "id": ci,
                "atoms": hc,
                "size": len(hc),
                "elements": {int(k): int(v) for k, v in zip(*np.unique(z[hc], return_counts=True))},
            })
        hbonds = []
        for hb in hbonds_full:
            dh = full_to_heavy[hb["donor"]]
            ah = full_to_heavy[hb["acc"]]
            hbonds.append({
                "label": f"c{hb['donor_comp']}->c{hb['acc_comp']}_D{dh}_A{ah}",
                "donor_comp": hb["donor_comp"],
                "acc_comp": hb["acc_comp"],
                "donor": dh,
                "donor_z": hb["donor_z"],
                "h": None,
                "acc": ah,
                "acc_z": hb["acc_z"],
                "d_ha_med_train": None,
                "d_da_med_train": float(d_med[dh, ah]),
            })

    # 1-3 geminal angle pairs strictly from 1-2 adjacency
    A = len(z)
    adj_int = is_bond.astype(np.int32)
    two_hop = (adj_int @ adj_int) > 0
    is_13 = two_hop & (~is_bond) & (~np.eye(A, dtype=bool))

    # Build undirected covalent + 1-3 edge list (i < j), ZERO cls == 2!
    cov_i_list: List[int] = []
    cov_j_list: List[int] = []
    cov_cls_list: List[int] = []
    cov_d0_list: List[float] = []
    cov_type_keys: List[Tuple[int, int, int, int]] = []
    for i in range(A):
        for j in range(i + 1, A):
            if is_bond[i, j]:
                cls = 0
            elif is_13[i, j]:
                cls = 1
            else:
                continue
            cov_i_list.append(i)
            cov_j_list.append(j)
            cov_cls_list.append(cls)
            d0 = float(d_med[i, j])
            cov_d0_list.append(d0)
            z_lo, z_hi = min(int(z[i]), int(z[j])), max(int(z[i]), int(z[j]))
            # Quantize d0 to 0.2 A buckets so single vs double bonds get separate stiffness types
            cov_type_keys.append((cls, z_lo, z_hi, int(round(d0 * 5.0))))

    unique_types = sorted(set(cov_type_keys))
    type_to_id = {k: idx for idx, k in enumerate(unique_types)}
    cov_type_id = np.array([type_to_id[k] for k in cov_type_keys], dtype=np.int64)

    return {
        "is_bond": is_bond,
        "is_13": is_13,
        "bond_i": np.array([i for i, c in zip(cov_i_list, cov_cls_list) if c == 0], dtype=np.int64),
        "bond_j": np.array([j for j, c in zip(cov_j_list, cov_cls_list) if c == 0], dtype=np.int64),
        "cov_edge_i": np.array(cov_i_list, dtype=np.int64),
        "cov_edge_j": np.array(cov_j_list, dtype=np.int64),
        "cov_edge_cls": np.array(cov_cls_list, dtype=np.int64),
        "cov_d0": np.array(cov_d0_list, dtype=np.float64),
        "cov_edge_type": cov_type_id,
        "n_cov_types": len(unique_types),
        "n_bonds": int(sum(1 for c in cov_cls_list if c == 0)),
        "n_angles_13": int(sum(1 for c in cov_cls_list if c == 1)),
        "n_components": len(comps),
        "components": comps,
        "hbonds": hbonds,
        "base_pairs": bp_pairs,
    }


def load_molecule_dataset(
    molecule: str,
    heavy_only: bool = False,
    n_train: int = 500,
    n_val: int = 200,
    n_test: int = 200,
) -> Dict[str, Any]:
    """Load MD17/MD22 dataset with strict chronological splits (gap >= 2,000 frames)."""
    if molecule not in DATASET_SPECS:
        raise ValueError(f"Unknown molecule={molecule}. Choose from {list(DATASET_SPECS.keys())}")
    spec = DATASET_SPECS[molecule]
    data = np.load(spec["path"], allow_pickle=True)

    R_full = np.asarray(data["R"], dtype=np.float64)
    F_full = np.asarray(data["F"], dtype=np.float64)
    E_full = np.asarray(data["E"], dtype=np.float64).reshape(-1)
    z_full = np.asarray(data["z"], dtype=np.int64).reshape(-1)
    N_total = len(R_full)

    tr_s, tr_e = spec["train_block"]
    va_s, va_e = spec["val_block"]
    te_s, te_e = spec["test_block"]
    te_e = min(te_e, N_total)

    # Strict chronological gap verification (even accounting for t-1 / t+1 velocity stencil)
    assert tr_e + 2000 <= va_s, f"Train-Val gap < 2000: {tr_e} -> {va_s}"
    assert va_e + 2000 <= te_s, f"Val-Test gap < 2000: {va_e} -> {te_s}"

    # Deterministic strided frames strictly inside [start+1, end-2]
    train_idx = np.linspace(tr_s + 1, tr_e - 2, n_train, dtype=np.int64)
    val_idx = np.linspace(va_s + 1, va_e - 2, n_val, dtype=np.int64)
    test_idx = np.linspace(te_s + 1, te_e - 2, n_test, dtype=np.int64)
    assert len(np.unique(train_idx)) == n_train
    assert len(np.unique(val_idx)) == n_val
    assert len(np.unique(test_idx)) == n_test
    assert int(train_idx.max()) + 2000 <= int(val_idx.min()), "Split gap violation train->val"
    assert int(val_idx.max()) + 2000 <= int(test_idx.min()), "Split gap violation val->test"

    # Compute median pairwise distances STRICTLY from train frames
    R_tr_full = R_full[train_idx]
    D_tr_full = np.linalg.norm(R_tr_full[:, :, None, :] - R_tr_full[:, None, :, :], axis=-1)
    d_med_full = np.median(D_tr_full, axis=0)
    topo = _identify_topology(z_full, d_med_full, heavy_only=heavy_only)

    if heavy_only:
        heavy_mask = z_full > 1
        R_all = R_full[:, heavy_mask, :]
        F_all = F_full[:, heavy_mask, :]
        z = z_full[heavy_mask]
    else:
        R_all = R_full
        F_all = F_full
        z = z_full

    A = len(z)
    z_idx = np.array([Z_TO_IDX[int(zi)] for zi in z], dtype=np.int64)
    masses = np.array([MASS_MAP[int(zi)] for zi in z], dtype=np.float64)
    dt_fs = float(spec["dt_fs"])

    # Exact central-difference velocities on training frames for reference DFT temperature & KE
    V_tr = (R_all[train_idx + 1] - R_all[train_idx - 1]) / (2.0 * dt_fs)
    v_com_tr = (V_tr * masses[None, :, None]).sum(axis=1, keepdims=True) / masses.sum()
    V_tr0 = V_tr - v_com_tr
    ke_tr = 0.5 * (masses[None, :] * (V_tr0 ** 2).sum(axis=-1)).sum(axis=-1) / KCAL_CONV
    temp_tr = 2.0 * ke_tr / ((3 * A - 3) * KB_KCAL)

    # Center DFT energies in FP64 strictly from train frames to eliminate FP32 catastrophic cancellation
    E_offset_kcal = float(E_full[train_idx].mean())
    E_centered = E_full - E_offset_kcal

    return {
        "molecule": molecule,
        "heavy_only": bool(heavy_only),
        "dt_fs": dt_fs,
        "r_cut": float(spec["r_cut"]),
        "n_roll_default": int(spec["n_roll_default"]),
        "A": A,
        "z": z,
        "z_idx": z_idx,
        "masses": masses,
        "R_all": R_all,
        "F_all": F_all,
        "E_all": E_centered,
        "E_offset_kcal": E_offset_kcal,
        "E_mean_train": 0.0,
        "train_block": (tr_s, tr_e),
        "val_block": (va_s, va_e),
        "test_block": (te_s, te_e),
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "dft_ke_mean_train": float(ke_tr.mean()),
        "dft_ke_std_train": float(ke_tr.std(ddof=1)),
        "dft_temp_K_train": float(temp_tr.mean()),
        "topo": topo,
    }


def sample_rollout_windows(
    mol: Dict[str, Any],
    split: str,
    horizon_steps: int,
    n_rollouts: int,
) -> Dict[str, Any]:
    """Extract contiguous trajectory windows strictly inside the requested chronological block."""
    if split == "train":
        b_s, b_e = mol["train_block"]
    elif split == "val":
        b_s, b_e = mol["val_block"]
    elif split == "test":
        b_s, b_e = mol["test_block"]
    else:
        raise ValueError(f"Unknown split={split}")

    # Valid start t needs t-1 >= b_s and t + horizon_steps + 1 <= b_e - 1
    min_start = b_s + 1
    max_start = b_e - horizon_steps - 2
    if max_start < min_start:
        raise ValueError(
            f"Block {split}=({b_s},{b_e}) too short for horizon_steps={horizon_steps}!"
        )
    starts = np.linspace(min_start, max_start, n_rollouts, dtype=np.int64)
    starts = np.unique(starts)
    if len(starts) < n_rollouts:
        # Fallback to dense range if block is tight
        starts = np.arange(min_start, max_start + 1, dtype=np.int64)[:n_rollouts]

    # Strict chronological safety assertions
    max_touched = int(starts.max()) + horizon_steps + 1
    min_touched = int(starts.min()) - 1
    assert min_touched >= b_s and max_touched < b_e
    if split == "train":
        assert max_touched + 2000 <= mol["val_block"][0]
    elif split == "val":
        assert min_touched >= mol["train_block"][1] + 2000
        assert max_touched + 2000 <= mol["test_block"][0]
    elif split == "test":
        assert min_touched >= mol["val_block"][1] + 2000

    R_all = mol["R_all"]
    F_all = mol["F_all"]
    dt = mol["dt_fs"]
    masses = mol["masses"]
    m_sum = masses.sum()
    A = mol["A"]
    B = len(starts)

    R_win = np.zeros((B, horizon_steps + 1, A, 3), dtype=np.float64)
    V_win = np.zeros((B, horizon_steps + 1, A, 3), dtype=np.float64)
    F_win = np.zeros((B, horizon_steps + 1, A, 3), dtype=np.float64)

    for bi, t0 in enumerate(starts):
        sl = slice(t0, t0 + horizon_steps + 1)
        R_seg = R_all[sl]
        V_seg = (R_all[t0 + 1 : t0 + horizon_steps + 2] - R_all[t0 - 1 : t0 + horizon_steps]) / (2.0 * dt)
        F_seg = F_all[sl]
        # Remove COM position at t=0 and COM velocity at every step
        r_com0 = (R_seg[0] * masses[:, None]).sum(axis=0, keepdims=True) / m_sum
        R_seg_c = R_seg - r_com0[None, :, :]
        v_com = (V_seg * masses[None, :, None]).sum(axis=1, keepdims=True) / m_sum
        V_seg_c = V_seg - v_com
        R_win[bi] = R_seg_c
        V_win[bi] = V_seg_c
        F_win[bi] = F_seg

    return {
        "starts": starts,
        "R": R_win,
        "V": V_win,
        "F": F_win,
    }


# ==============================================================================
# 3. Smooth C^infty Geometry Primitives & Normalization Layers
# ==============================================================================

def smooth_pairwise_geom(
    R: Tensor,
    r_cut: float,
    eps: float = 1e-8,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute smooth pairwise distances, squared-cosine cutoff, unit vectors, and off-diag mask.

    Uses d_ij = sqrt(||R_i - R_j||^2 + eps^2 + eye_ij) so:
      - For all i != j: exact sqrt(||R_i - R_j||^2 + eps^2)
      - For all i == j: constant 1.0 with identically zero 1st & 2nd derivatives (safe under create_graph=True!)
    Cutoff f_cut(d) = [0.5 * (cos(pi * d / r_cut) + 1)]^2 for d < r_cut else 0 has continuous
    0th, 1st, 2nd, and 3rd derivatives at d = r_cut.
    """
    B, A, _ = R.shape
    diff = R.unsqueeze(2) - R.unsqueeze(1)  # [B, A, A, 3]: R_i - R_j
    eye = torch.eye(A, device=R.device, dtype=R.dtype).unsqueeze(0)  # [1, A, A]
    off_diag = 1.0 - eye
    d2 = (diff * diff).sum(dim=-1)  # [B, A, A]
    d_ij = torch.sqrt(d2 + (eps * eps) + eye)  # [B, A, A]

    inside = (d_ij < r_cut) & (eye < 0.5)
    u = torch.where(inside, d_ij / float(r_cut), torch.ones_like(d_ij))
    c = 0.5 * (torch.cos(math.pi * u) + 1.0)
    f_cut = torch.where(inside, c * c, torch.zeros_like(d_ij))

    u_ij = (diff / d_ij.unsqueeze(-1)) * off_diag.unsqueeze(-1)
    return d_ij, f_cut, u_ij, eye


class GaussianRBF(nn.Module):
    """Smooth Gaussian radial basis expansion multiplied by smooth cutoff f_cut(d)."""

    def __init__(self, r_cut: float, n_rbf: int = 16, r_min: float = 0.5) -> None:
        super().__init__()
        self.r_cut = float(r_cut)
        self.n_rbf = int(n_rbf)
        centers = torch.linspace(r_min, r_cut, n_rbf)
        delta = (r_cut - r_min) / max(1, n_rbf - 1)
        gamma = 1.0 / (2.0 * (delta ** 2))
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", torch.tensor(gamma))

    def forward(self, d_ij: Tensor, f_cut: Tensor) -> Tensor:
        centers = self.centers.to(dtype=d_ij.dtype, device=d_ij.device)
        gamma = self.gamma.to(dtype=d_ij.dtype, device=d_ij.device)
        diff = d_ij.unsqueeze(-1) - centers.view(1, 1, 1, -1)
        return torch.exp(-gamma * (diff * diff)) * f_cut.unsqueeze(-1)


class RMSNorm(nn.Module):
    """Smooth Pre-RMSNorm used strictly in B1RMSNorm* baselines (never in Zero-LN models)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight.to(x.dtype)


class DynamicTanh(nn.Module):
    """Zero-LN Dynamic Tanh (Zhu et al., CVPR 2025): gamma * tanh(alpha * x) + beta."""

    def __init__(self, dim: int, alpha_init: float = 0.5) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1,), float(alpha_init)))
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        dt = x.dtype
        return self.weight.to(dt) * torch.tanh(self.alpha.to(dt) * x) + self.bias.to(dt)


class Derf(nn.Module):
    """Zero-LN Dynamic erf: gamma * erf(alpha * x + s) + beta."""

    def __init__(self, dim: int, alpha_init: float = 0.5, s_init: float = 0.0) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.full((1,), float(alpha_init)))
        self.s = nn.Parameter(torch.full((1,), float(s_init)))
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        dt = x.dtype
        return self.weight.to(dt) * torch.erf(self.alpha.to(dt) * x + self.s.to(dt)) + self.bias.to(dt)


def shifted_softplus(x: Tensor) -> Tensor:
    """Exact smooth SchNet shifted-softplus: ln(0.5 * exp(x) + 0.5) = softplus(x) - ln(2)."""
    return F.softplus(x) - math.log(2.0)


def smooth_cutoff_attention(
    Q: Tensor,
    K: Tensor,
    V: Tensor,
    edge_bias: Tensor,
    f_cut: Tensor,
    eye: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Smooth cutoff-localized attention with continuous derivatives at r_cut.

    Q, K, V: [B, H, A, dh]; edge_bias: [B, H, A, A]; f_cut, eye: [B, A, A].
    Returns (a_out [B, A, H*dh], P [B, H, A, A]).
    """
    B, H, A, dh = Q.shape
    logits = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(float(dh)) + edge_bias
    logits = logits - logits.amax(dim=-1, keepdim=True)
    # Envelope is strictly 1 on diagonal and f_cut(d_ij) off-diagonal -> denominator > 0 always!
    env = (f_cut + eye).unsqueeze(1)  # [B, 1, A, A]
    w = torch.exp(logits) * env
    P = w / (w.sum(dim=-1, keepdim=True) + 1e-12)
    a_out = torch.matmul(P, V).transpose(1, 2).reshape(B, A, H * dh)
    return a_out, P


# ==============================================================================
# 4. Conservative Covalent Energy Prior: HarmonicCovEnergy0 (1-2 + 1-3 ONLY)
# ==============================================================================

class HarmonicCovEnergy0(nn.Module):
    """Conservative harmonic prior strictly on 1-2 covalent bonds + 1-3 geminal angles.

    E_{0,cov}(R) = sum_{(i,j) in E_12 U E_13} 0.5 * k_{type(i,j)} * (d_ij - d0_ij)^2 + c_0
    with k = softplus(theta_k) > 0, smooth d_ij = sqrt(||R_i - R_j||^2 + eps^2), eps = 1e-8.
    ZERO non-bonded (cls == 2) edges, ZERO viscous damping, exact F_0 = -grad_R E_0.
    """

    def __init__(self, mol: Dict[str, Any], eps: float = 1e-8) -> None:
        super().__init__()
        topo = mol["topo"]
        self.eps = float(eps)
        self.n_edges = len(topo["cov_edge_i"])
        self.n_types = int(topo["n_cov_types"])
        self.register_buffer("edge_i", torch.tensor(topo["cov_edge_i"], dtype=torch.long))
        self.register_buffer("edge_j", torch.tensor(topo["cov_edge_j"], dtype=torch.long))
        self.register_buffer("edge_cls", torch.tensor(topo["cov_edge_cls"], dtype=torch.long))
        self.register_buffer("edge_type", torch.tensor(topo["cov_edge_type"], dtype=torch.long))
        self.register_buffer("d0_init", torch.tensor(topo["cov_d0"], dtype=torch.float64))

        # Verify ZERO cls == 2 edges exist
        assert int((self.edge_cls > 1).sum().item()) == 0, "Non-bonded edge detected in HarmonicCovEnergy0!"

        # Initialize positive stiffnesses per edge type (~300 for 1-2 bonds, ~60 for 1-3 angles)
        theta_init = torch.zeros(self.n_types, dtype=torch.float64)
        for tid in range(self.n_types):
            mask = self.edge_type == tid
            is_bond_type = int(self.edge_cls[mask][0].item()) == 0
            k0 = 300.0 if is_bond_type else 60.0
            # inverse softplus: log(exp(k0) - 1) ~ k0 for large k0
            theta_init[tid] = k0 if k0 > 20.0 else math.log(math.expm1(k0))
        self.theta_k = nn.Parameter(theta_init)
        self.delta_d0 = nn.Parameter(torch.zeros(self.n_edges, dtype=torch.float64))
        self.c0 = nn.Parameter(torch.tensor(float(mol["E_mean_train"]), dtype=torch.float64))

    def k_per_edge(self, dtype: torch.dtype) -> Tensor:
        k_types = F.softplus(self.theta_k.to(dtype))
        return k_types[self.edge_type]

    def d0_per_edge(self, dtype: torch.dtype) -> Tensor:
        return self.d0_init.to(dtype) + 0.15 * torch.tanh(self.delta_d0.to(dtype))

    def energy(self, R: Tensor) -> Tensor:
        """Return scalar potential energy E_0(R) of shape [B]."""
        dt = R.dtype
        ri = R[:, self.edge_i, :]
        rj = R[:, self.edge_j, :]
        diff = ri - rj
        d_ij = torch.sqrt((diff * diff).sum(dim=-1) + (self.eps * self.eps))
        k_e = self.k_per_edge(dt).unsqueeze(0)
        d0_e = self.d0_per_edge(dt).unsqueeze(0)
        e_pair = 0.5 * k_e * (d_ij - d0_e).pow(2)
        return e_pair.sum(dim=-1) + self.c0.to(dt)

    def energy_and_forces(self, R: Tensor, create_graph: bool = False) -> Tuple[Tensor, Tensor]:
        """Exact conservative E_0(R) and F_0 = -grad_R E_0(R)."""
        R_in = R if R.requires_grad else R.detach().requires_grad_(True)
        E = self.energy(R_in)
        grad_R = torch.autograd.grad(
            E.sum(), R_in, create_graph=create_graph, retain_graph=create_graph
        )[0]
        return E, -grad_R


def fit_harmonic_cov_energy0(
    mol: Dict[str, Any],
    device: torch.device,
    steps: int = 800,
    lr: float = 0.1,
    seed: int = 42,
    train_idx: Optional[np.ndarray] = None,
) -> Tuple[HarmonicCovEnergy0, Dict[str, float]]:
    """Fit HarmonicCovEnergy0 strictly on training DFT forces + energies."""
    seed_everything(seed)
    law = HarmonicCovEnergy0(mol).to(device=device, dtype=torch.float64)
    idx = mol["train_idx"] if train_idx is None else np.asarray(train_idx, dtype=np.int64)
    assert int(idx.min()) >= mol["train_block"][0] and int(idx.max()) < mol["train_block"][1], (
        "fit_harmonic_cov_energy0 received indices outside train_block!"
    )
    R_tr = torch.tensor(mol["R_all"][idx], dtype=torch.float64, device=device)
    F_tr = torch.tensor(mol["F_all"][idx], dtype=torch.float64, device=device)
    E_tr = torch.tensor(mol["E_all"][idx], dtype=torch.float64, device=device)

    # For heavy-only mode, F_tr has nonzero instantaneous net force; project target to zero-net
    # (mathematically equivalent for zero-net F_0 under MSE, keeps reported loss interpretable)
    if mol["heavy_only"]:
        F_tr_fit = F_tr - F_tr.mean(dim=1, keepdim=True)
    else:
        F_tr_fit = F_tr

    # Stage A: fast analytical-style optimization via Adam + LBFGS on full train set (N=500)
    opt = torch.optim.Adam(
        [
            {"params": [law.theta_k], "lr": lr * 10.0},
            {"params": [law.delta_d0], "lr": lr * 0.05},
            {"params": [law.c0], "lr": lr * 5.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
    for _ in range(steps):
        opt.zero_grad()
        E_p, F_p = law.energy_and_forces(R_tr, create_graph=True)
        loss_f = F.mse_loss(F_p, F_tr_fit)
        loss_e = F.mse_loss(E_p, E_tr) if not mol["heavy_only"] else (E_p.mean() - E_tr.mean()).pow(2)
        loss = 0.99 * loss_f + 0.01 * loss_e
        loss.backward()
        opt.step()
        sched.step()

    # Exact closed-form energy offset alignment on train set
    with torch.no_grad():
        E_p0 = law.energy(R_tr)
        law.c0.add_((E_tr - E_p0).mean())

    # Evaluate train fit
    R_ev = R_tr.detach().requires_grad_(True)
    E_ev, F_ev = law.energy_and_forces(R_ev, create_graph=False)
    stats = {
        "train_force_mae": float((F_ev - F_tr_fit).abs().mean().item()),
        "train_force_rmse": float(torch.sqrt(((F_ev - F_tr_fit) ** 2).mean()).item()),
        "train_energy_mae": float((E_ev - E_tr).abs().mean().item()),
        "k_min": float(F.softplus(law.theta_k).min().item()),
        "k_max": float(F.softplus(law.theta_k).max().item()),
    }
    return law, stats


# ==============================================================================
# 5. Shared Smooth Molecular Geometry Encoder (Unit-RMS, Zero-LN)
# ==============================================================================

class MolGeometryEncoder(nn.Module):
    """Shared smooth C^infty molecular encoder producing unit-RMS node state x0 and edge_bias.

    Contains ZERO LayerNorm/RMSNorm/BatchNorm/GroupNorm.
    Scales x0 by fixed analytic factor so initial std(x0) ~ 1.0 identically for all looped models.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        r_cut: float,
        n_rbf: int = 16,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.r_cut = float(r_cut)
        self.n_rbf = int(n_rbf)

        self.rbf = GaussianRBF(r_cut=r_cut, n_rbf=n_rbf)
        self.z_emb = nn.Embedding(NUM_ATOM_TYPES, d_model)
        self.env_lin1 = nn.Linear(n_rbf + NUM_ATOM_TYPES, d_model // 2)
        self.env_lin2 = nn.Linear(d_model // 2, d_model)
        self.edge_lin1 = nn.Linear(n_rbf, 16)
        self.edge_lin2 = nn.Linear(16, n_heads)
        self._init_weights()

    def _init_weights(self) -> None:
        # Unit-RMS embedding: std ~ 0.8 from atom embedding + ~0.6 from radial environment -> total std ~ 1.0
        nn.init.normal_(self.z_emb.weight, mean=0.0, std=0.8)
        nn.init.xavier_normal_(self.env_lin1.weight, gain=1.0)
        nn.init.zeros_(self.env_lin1.bias)
        nn.init.xavier_normal_(self.env_lin2.weight, gain=0.8)
        nn.init.zeros_(self.env_lin2.bias)
        nn.init.xavier_normal_(self.edge_lin1.weight, gain=1.0)
        nn.init.zeros_(self.edge_lin1.bias)
        nn.init.normal_(self.edge_lin2.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.edge_lin2.bias)

    def forward(
        self,
        R: Tensor,
        z_idx: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Encode 3D coordinates R [B, A, 3] and atom types z_idx [A] or [B, A].

        Returns: (x0, edge_bias, rbf, d_ij, f_cut, u_ij, eye)
        """
        B, A, _ = R.shape
        dt = R.dtype
        if z_idx.ndim == 1:
            z_b = z_idx.unsqueeze(0).expand(B, -1)
        else:
            z_b = z_idx

        d_ij, f_cut, u_ij, eye = smooth_pairwise_geom(R, self.r_cut)
        rbf = self.rbf(d_ij, f_cut)  # [B, A, A, n_rbf]

        # Atom-type one-hot for neighbor environment
        z_oh = F.one_hot(z_b, num_classes=NUM_ATOM_TYPES).to(dt)  # [B, A, 4]
        z_j = z_oh.unsqueeze(1).expand(B, A, A, NUM_ATOM_TYPES)
        env_in = torch.cat((rbf, z_j * f_cut.unsqueeze(-1)), dim=-1)
        env_msg = self.env_lin2(F.silu(self.env_lin1(env_in))) * f_cut.unsqueeze(-1)
        deg = f_cut.sum(dim=-1, keepdim=True) + 1.0  # smooth, strictly >= 1.0
        env_agg = env_msg.sum(dim=2) / torch.sqrt(deg)

        x0 = self.z_emb(z_b).to(dt) + env_agg  # unit-RMS (~1.0 std)
        edge_bias = self.edge_lin2(F.silu(self.edge_lin1(rbf)))  # [B, A, A, H]
        edge_bias = edge_bias.permute(0, 3, 1, 2).contiguous()  # [B, H, A, A]
        return x0, edge_bias, rbf, d_ij, f_cut, u_ij, eye


# ==============================================================================
# 6. Pure Zero-LN Cayley SU(2) + Elsasser + SwiGLU Molecular Loop Block (NO Cl(1,2))
# ==============================================================================

def quat_left_boris_double(h: Tensor, t: Tensor) -> Tensor:
    """Exact Double-Angle Cayley SU(2) / SO(4) quaternion rotation (strictly norm-preserving).

    h: [B, A, K, 4], t: [B, A, K, 3] -> [B, A, K, 4].
    C^infty smooth everywhere (denominator 1 + ||t||^2 >= 1) and ||Q(t) h||_2 === ||h||_2.
    """
    t2 = (t * t).sum(dim=-1, keepdim=True)
    inv = 1.0 / (1.0 + t2)
    a = (1.0 - t2) * inv
    b = 2.0 * inv
    uw = (a * a - b * b * t2).squeeze(-1)
    sv = (2.0 * a * b).squeeze(-1)
    tx, ty, tz = t.unbind(dim=-1)
    ux, uy, uz = sv * tx, sv * ty, sv * tz
    hw, hx, hy, hz = h.unbind(dim=-1)
    return torch.stack(
        (
            uw * hw - ux * hx - uy * hy - uz * hz,
            uw * hx + ux * hw + uy * hz - uz * hy,
            uw * hy - ux * hz + uy * hw + uz * hx,
            uw * hz + ux * hy - uy * hx + uz * hw,
        ),
        dim=-1,
    )


def dirac_chirality_swap_u(u_4d: Tensor, s: Tensor) -> Tensor:
    """Within-species rational Cayley Dirac bi-spinor chirality swap on u_4d: [B, A, n_spin_u, 4].

    Preserves fast/slow timescale separation and ||u_L||^2 + ||u_R||^2 identically.
    """
    n_spin_u = u_4d.shape[-2]
    n_pairs = s.shape[-2]
    n_fast_pairs = max(1, (3 * n_pairs) // 4) if n_pairs >= 2 else 1
    if n_pairs == 2:
        n_fast_pairs = 1
    n_slow_pairs = n_pairs - n_fast_pairs
    fast_split = n_fast_pairs
    fast_end = 2 * n_fast_pairs
    slow_mid = fast_end + n_slow_pairs
    assert slow_mid + n_slow_pairs == n_spin_u

    uFL = u_4d[..., :fast_split, :]
    uFR = u_4d[..., fast_split:fast_end, :]
    sF = s[..., :n_fast_pairs, :]
    sF2 = sF * sF
    invF = 1.0 / (1.0 + sF2)
    cF = (1.0 - sF2) * invF
    xiF = (2.0 * sF) * invF

    if n_slow_pairs == 0:
        return torch.cat((cF * uFL + xiF * uFR, -xiF * uFL + cF * uFR), dim=-2)

    uSL = u_4d[..., fast_end:slow_mid, :]
    uSR = u_4d[..., slow_mid:, :]
    sS = s[..., n_fast_pairs:, :]
    sS2 = sS * sS
    invS = 1.0 / (1.0 + sS2)
    cS = (1.0 - sS2) * invS
    xiS = (2.0 * sS) * invS

    return torch.cat(
        (
            cF * uFL + xiF * uFR,
            -xiF * uFL + cF * uFR,
            cS * uSL + xiS * uSR,
            -xiS * uSL + cS * uSR,
        ),
        dim=-2,
    )


class CayleyElsasserMolBlock(nn.Module):
    """Pure Zero-LN Cayley SU(2) + Elsasser-Helicity + Ponderomotive SwiGLU MolBlock (NO Cl(1,2)).

    Exact cand_f_v1_nocl physics adapted to smooth C^infty molecular graphs:
      - State h = [B, u] in R^{B x A x d}, d % 32 == 0, K = d // 4 quaternion 4-blocks.
      - Smooth distance-cutoff attention P_ij -> strictly antisymmetric Omega_ij = 0.5*(M - M^T).
      - Double-angle Cayley SU(2) spinor rotation + Dirac chirality swap (norm-preserving).
      - Biot-Savart curl A = Omega (J B) + positive-definite Elsasser-Helicity retraction
        locking I_k(B; Omega) = I_{k,0} across arbitrary loop depth T = 8..256.
      - Standard Ponderomotive SwiGLU FFN silu(2*tanh(g0/2)) * u0 (NO Cl(1,2)!).
      - ZERO LayerNorm / RMSNorm / BatchNorm / GroupNorm / F.normalize anywhere.
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        h_ff: int = 24,
        c_q: float = 10.0,
        c_s: float = 8.0,
    ) -> None:
        super().__init__()
        if d_model % 32 != 0 or (d_model // 4) % n_heads != 0:
            raise ValueError(f"d_model={d_model} must satisfy d%32==0 and (d//4)%H==0")

        self.d_model = int(d_model)
        self.H = int(n_heads)
        self.dh = d_model // n_heads
        self.K = d_model // 4
        self.d_half = d_model // 2
        self.Kh = self.K // n_heads
        self.n_spin_u = self.d_half // 4
        self.Mu = self.n_spin_u // 2
        self.n_fast_pairs = 1 if self.Mu == 2 else max(1, (3 * self.Mu) // 4)
        self.n_slow_pairs = self.Mu - self.n_fast_pairs
        self.u_fast_dim = 8 * self.n_fast_pairs
        self.u_slow_dim = 8 * self.n_slow_pairs
        self.h_ff = int(h_ff)

        self.out_ebs = d_model + 3 * self.K + self.Mu
        self.d_in_ff = d_model + self.d_half

        self.c_q = float(c_q)
        self.c_s = float(c_s)
        self.au_min = 0.002
        self.au_max = 0.60

        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.Wo_ebs = nn.Linear(d_model, self.out_ebs, bias=False)
        self.Wext_ebs = nn.Linear(d_model, self.out_ebs, bias=False)
        self.Wgu = nn.Linear(self.d_in_ff, 2 * h_ff, bias=False)
        self.W2_ebs = nn.Linear(h_ff, self.out_ebs, bias=False)

        # ETD1 damping & input coupling rates
        e1_init = torch.logspace(math.log10(0.25), math.log10(0.45), self.d_half)
        e2_init = torch.logspace(math.log10(0.18), math.log10(0.32), self.d_half)
        self.eta_B1_raw = nn.Parameter(torch.log((e1_init - 0.10) / (0.70 - e1_init)))
        self.eta_B2_raw = nn.Parameter(torch.log((e2_init - 0.08) / (0.60 - e2_init)))
        self.b_B1_raw = nn.Parameter(torch.full((self.d_half,), math.log(0.65 / (1.5 - 0.65))))
        self.b_B2_raw = nn.Parameter(torch.full((self.d_half,), math.log(0.20 / (1.5 - 0.20))))

        au_parts = [torch.logspace(math.log10(0.14), math.log10(0.42), self.u_fast_dim)]
        if self.u_slow_dim > 0:
            au_parts.append(torch.logspace(math.log10(0.004), math.log10(0.025), self.u_slow_dim))
        au_init = torch.cat(au_parts, dim=0)
        au_logit = torch.log((au_init - self.au_min) / (self.au_max - au_init))
        self.a_u1 = nn.Parameter(au_logit.clone())
        self.a_u2 = nn.Parameter(au_logit.clone())
        self.b_u1_raw = nn.Parameter(torch.full((self.d_half,), math.log(0.65 / (1.5 - 0.65))))
        self.b_u2_raw = nn.Parameter(torch.full((self.d_half,), math.log(0.20 / (1.5 - 0.20))))

        # Elsasser-Helicity coupling parameters
        self.gamma_H_raw = nn.Parameter(torch.full((self.K,), math.log(0.35 / (0.60 - 0.35))))
        self.mu_raw = nn.Parameter(torch.full((self.K,), math.atanh(0.25 / 0.45)))
        self.w_alf_raw = nn.Parameter(torch.zeros(self.K))

        # Cayley SU(2) & Dirac swap strength parameters
        wB_logit = math.log(0.6 / (3.0 - 0.6))
        ws_logit = math.log(0.6 / (3.0 - 0.6))
        self.wB1_raw = nn.Parameter(torch.full((self.K,), wB_logit))
        self.wB2_raw = nn.Parameter(torch.full((self.K,), wB_logit))
        self.wB_ext_raw = nn.Parameter(torch.full((self.K,), math.log(0.75 / (1.5 - 0.75))))
        self.ws1_raw = nn.Parameter(torch.full((self.Mu,), ws_logit))
        self.ws2_raw = nn.Parameter(torch.full((self.Mu,), ws_logit))
        self.ws_ext_raw = nn.Parameter(torch.full((self.Mu,), math.log(0.75 / (2.0 - 0.75))))

        self._init_weights()

    def _init_weights(self) -> None:
        d = self.d_model
        with torch.no_grad():
            for i in range(3):
                nn.init.xavier_normal_(self.Wqkv.weight[i * d : (i + 1) * d], gain=1.0)
            nn.init.xavier_normal_(self.Wo_ebs.weight[:d], gain=1.0)
            nn.init.xavier_normal_(self.Wo_ebs.weight[d:], gain=0.5)
            nn.init.orthogonal_(self.Wext_ebs.weight[:d])
            nn.init.zeros_(self.Wext_ebs.weight[d:])
            for i in range(2):
                nn.init.xavier_normal_(self.Wgu.weight[i * self.h_ff : (i + 1) * self.h_ff], gain=1.0)
            nn.init.xavier_normal_(self.W2_ebs.weight[:d], gain=0.85)
            nn.init.xavier_normal_(self.W2_ebs.weight[d:], gain=0.5)
            nn.init.normal_(self.w_alf_raw, mean=0.0, std=0.15)

    def project_coil(self, u: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        Bsz, A, _ = u.shape
        d = self.d_model
        dt = u.dtype
        ext = self.Wext_ebs(u)
        wB_ext = (1.5 * torch.sigmoid(self.wB_ext_raw.to(dt))).view(1, 1, self.K, 1)
        ws_ext = (2.0 * torch.sigmoid(self.ws_ext_raw.to(dt))).view(1, 1, self.Mu, 1)
        E_ext = ext[..., :d]
        t_ext = wB_ext * torch.tanh(ext[..., d : d + 3 * self.K]).reshape(Bsz, A, self.K, 3)
        s_ext = ws_ext * torch.tanh(ext[..., d + 3 * self.K :]).reshape(Bsz, A, self.Mu, 1)
        return E_ext, t_ext, s_ext

    def precompute_I0(self, B0_flat: Tensor) -> Tensor:
        Bsz, A, _ = B0_flat.shape
        b2 = B0_flat.reshape(Bsz, A, self.K, 2).pow(2).sum(dim=-1)
        return 0.5 * b2.mean(dim=1)  # [Bsz, K]

    def _compute_omega(self, P: Tensor) -> Tensor:
        col_sum = P.sum(dim=-2, keepdim=True)
        M = P / (1.0 + col_sum)
        return 0.5 * (M - M.transpose(-1, -2))

    def _apply_curl(self, X_2d: Tensor, Omega: Tensor) -> Tensor:
        Bsz, A, K, _ = X_2d.shape
        Xh = X_2d.reshape(Bsz, A, self.H, self.Kh, 2)
        JXh = torch.stack((Xh[..., 1], -Xh[..., 0]), dim=-1).permute(0, 2, 1, 3, 4)
        Ah = torch.matmul(Omega, JXh.reshape(Bsz, self.H, A, 2 * self.Kh))
        return Ah.permute(0, 2, 1, 3).reshape(Bsz, A, K, 2)

    def _elsasser_retract(
        self,
        B_cand: Tensor,
        Omega: Tensor,
        gamma_H: Tensor,
        I_target: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        eps = 1e-12 if B_cand.dtype == torch.float64 else 1e-6
        A_cand = self._apply_curl(B_cand, Omega)
        b2 = (B_cand * B_cand).sum(dim=-1)
        ba = (B_cand * A_cand).sum(dim=-1)
        gH = gamma_H.view(1, 1, self.K)
        I_cur = 0.5 * (b2 + gH * ba).mean(dim=1)
        scale = torch.sqrt((I_target + eps) / (I_cur + eps))
        sv = scale.unsqueeze(1).unsqueeze(-1)
        return sv * B_cand, sv * A_cand

    def _pair_rates_u(self, au: Tensor) -> Tensor:
        au_spin = au.view(self.n_spin_u, 4).mean(dim=-1)
        nf = self.n_fast_pairs
        fe = 2 * nf
        sm = fe + self.n_slow_pairs
        parts = [0.5 * (au_spin[:nf] + au_spin[nf:fe])]
        if self.n_slow_pairs > 0:
            parts.append(0.5 * (au_spin[fe:sm] + au_spin[sm:]))
        return torch.cat(parts, dim=0).view(1, 1, self.Mu, 1)

    def forward(
        self,
        h: Tensor,
        ext_fields: Tuple[Tensor, Tensor, Tensor],
        I0: Tensor,
        edge_bias: Tensor,
        f_cut: Tensor,
        eye: Tensor,
    ) -> Tensor:
        E_ext, t_ext, s_ext = ext_fields
        Bsz, A, d = h.shape
        dt = h.dtype

        # 1. Smooth distance-cutoff attention
        Q0, K0, V0 = self.Wqkv(h).chunk(3, dim=-1)
        Q = (self.c_q * torch.tanh(Q0 / self.c_q)).reshape(Bsz, A, self.H, self.dh).transpose(1, 2)
        K = (self.c_q * torch.tanh(K0 / self.c_q)).reshape(Bsz, A, self.H, self.dh).transpose(1, 2)
        V = V0.reshape(Bsz, A, self.H, self.dh).transpose(1, 2)
        a_out, P = smooth_cutoff_attention(Q, K, V, edge_bias, f_cut, eye)
        ebs1 = self.Wo_ebs(a_out)

        # 2. Substep 1: Cayley SU(2) + Dirac swap + Elsasser curl & retraction
        eta_B1 = 0.10 + 0.60 * torch.sigmoid(self.eta_B1_raw.to(dt))
        au1 = self.au_min + (self.au_max - self.au_min) * torch.sigmoid(self.a_u1.to(dt))
        F_B1 = ebs1[..., : self.d_half]
        F_u1 = ebs1[..., self.d_half : d]

        rate1_K = torch.cat((eta_B1, au1), dim=0).view(self.K, 4).mean(dim=-1).view(1, 1, self.K, 1)
        au1_Mu = self._pair_rates_u(au1)
        wB1 = (3.0 * torch.sigmoid(self.wB1_raw.to(dt))).view(1, 1, self.K, 1)
        ws1 = (3.0 * torch.sigmoid(self.ws1_raw.to(dt))).view(1, 1, self.Mu, 1)
        t1 = 0.25 * rate1_K * wB1 * torch.tanh(ebs1[..., d : d + 3 * self.K]).reshape(Bsz, A, self.K, 3) + t_ext
        s1 = 0.50 * au1_Mu * ws1 * torch.tanh(ebs1[..., d + 3 * self.K :]).reshape(Bsz, A, self.Mu, 1) + s_ext

        h_rot = quat_left_boris_double(h.reshape(Bsz, A, self.K, 4), t1).reshape(Bsz, A, d)
        B_rot = h_rot[..., : self.d_half]
        u_sw1 = dirac_chirality_swap_u(
            h_rot[..., self.d_half :].reshape(Bsz, A, self.n_spin_u, 4), s1
        ).reshape(Bsz, A, self.d_half)

        b_B1 = (1.5 * torch.sigmoid(self.b_B1_raw.to(dt))).view(1, 1, self.d_half)
        b_u1 = (1.5 * torch.sigmoid(self.b_u1_raw.to(dt))).view(1, 1, self.d_half)
        fb1_in = F_B1 + b_B1 * E_ext[..., : self.d_half]
        fu1_in = F_u1 + b_u1 * E_ext[..., self.d_half :]

        eta1_v = eta_B1.view(1, 1, self.d_half)
        au1_v = au1.view(1, 1, self.d_half)

        Omega = self._compute_omega(P)
        gamma_H = 0.60 * torch.sigmoid(self.gamma_H_raw.to(dt))
        mu = (0.45 * torch.tanh(self.mu_raw.to(dt))).view(1, 1, self.K, 1)
        w_alf = (0.45 * torch.tanh(self.w_alf_raw.to(dt))).view(1, 1, self.K, 1)

        A1_pre = self._apply_curl(B_rot.reshape(Bsz, A, self.K, 2), Omega)
        B_tgt1 = self.c_s * torch.tanh(fb1_in / self.c_s) + (mu * A1_pre).reshape(Bsz, A, self.d_half)
        B_cand1 = (1.0 - eta1_v) * B_rot + eta1_v * B_tgt1
        B_mid_2d, A_mid_2d = self._elsasser_retract(B_cand1.reshape(Bsz, A, self.K, 2), Omega, gamma_H, I0)
        B_mid = B_mid_2d.reshape(Bsz, A, self.d_half)
        u_drive1 = self.c_s * torch.tanh(fu1_in / self.c_s) - (w_alf * A_mid_2d).reshape(Bsz, A, self.d_half)
        u_mid = (1.0 - au1_v) * u_sw1 + au1_v * u_drive1
        h_mid = torch.cat((B_mid, u_mid), dim=-1)

        # 3. Ponderomotive SwiGLU FFN (NO Cl(1,2)!)
        glu_in = torch.cat((h_mid, A_mid_2d.reshape(Bsz, A, self.d_half)), dim=-1)
        g0, u0 = self.Wgu(glu_in).chunk(2, dim=-1)
        m_hid = F.silu(2.0 * torch.tanh(g0 / 2.0)) * u0
        ebs2 = self.W2_ebs(m_hid)

        # 4. Substep 2: Cayley SU(2) + Dirac swap + ETD1 + Elsasser retraction
        eta_B2 = 0.08 + 0.52 * torch.sigmoid(self.eta_B2_raw.to(dt))
        au2 = self.au_min + (self.au_max - self.au_min) * torch.sigmoid(self.a_u2.to(dt))
        F_B2 = ebs2[..., : self.d_half]
        F_u2 = ebs2[..., self.d_half : d]

        rate2_K = torch.cat((eta_B2, au2), dim=0).view(self.K, 4).mean(dim=-1).view(1, 1, self.K, 1)
        au2_Mu = self._pair_rates_u(au2)
        wB2 = (3.0 * torch.sigmoid(self.wB2_raw.to(dt))).view(1, 1, self.K, 1)
        ws2 = (3.0 * torch.sigmoid(self.ws2_raw.to(dt))).view(1, 1, self.Mu, 1)
        t2 = 0.25 * rate2_K * wB2 * torch.tanh(ebs2[..., d : d + 3 * self.K]).reshape(Bsz, A, self.K, 3)
        s2 = 0.50 * au2_Mu * ws2 * torch.tanh(ebs2[..., d + 3 * self.K :]).reshape(Bsz, A, self.Mu, 1)

        h_rot2 = quat_left_boris_double(h_mid.reshape(Bsz, A, self.K, 4), t2).reshape(Bsz, A, d)
        B_rot2 = h_rot2[..., : self.d_half]
        u_sw2 = dirac_chirality_swap_u(
            h_rot2[..., self.d_half :].reshape(Bsz, A, self.n_spin_u, 4), s2
        ).reshape(Bsz, A, self.d_half)

        b_B2 = (1.5 * torch.sigmoid(self.b_B2_raw.to(dt))).view(1, 1, self.d_half)
        b_u2 = (1.5 * torch.sigmoid(self.b_u2_raw.to(dt))).view(1, 1, self.d_half)
        fb2_in = F_B2 + b_B2 * E_ext[..., : self.d_half]
        fu2_in = 0.5 * u_sw2 + F_u2 + b_u2 * E_ext[..., self.d_half :]

        eta2_v = eta_B2.view(1, 1, self.d_half)
        au2_v = au2.view(1, 1, self.d_half)
        B_tgt2 = self.c_s * torch.tanh(fb2_in / self.c_s)
        B_cand2 = (1.0 - eta2_v) * B_rot2 + eta2_v * B_tgt2
        u_drive2 = self.c_s * torch.tanh(fu2_in / self.c_s)
        u_next = (1.0 - au2_v) * u_sw2 + au2_v * u_drive2

        B_next_2d, _ = self._elsasser_retract(B_cand2.reshape(Bsz, A, self.K, 2), Omega, gamma_H, I0)
        return torch.cat((B_next_2d.reshape(Bsz, A, self.d_half), u_next), dim=-1)


# ==============================================================================
# 7. Fair Looped Transformer Baselines: B1RMSNorm / DyT / Derf
# ==============================================================================

class _NormedTransformerMolBlock(nn.Module):
    """Shared implementation for fair B1RMSNormMolBlock, DyTMolBlock, and DerfMolBlock.

    Exact fairness invariants:
      - res_scale = 0.25 on w_u, w_o, and w_down (never double-scaled).
      - Active final_norm applied before readout while preserving h recurrence.
      - Identical smooth cutoff attention & SwiGLU FFN across all 3 variants.
      - Zero RMSNorm inside DyT / Derf variants.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        norm_kind: str,
        res_scale: float = 0.25,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.H = int(n_heads)
        self.dh = d_model // n_heads
        self.d_ff = int(d_ff)
        self.norm_kind = norm_kind
        self.res_scale = float(res_scale)

        def _make_norm(dim: int) -> nn.Module:
            if norm_kind == "rmsnorm":
                return RMSNorm(dim)
            if norm_kind == "dyt":
                return DynamicTanh(dim, alpha_init=0.5)
            if norm_kind == "derf":
                return Derf(dim, alpha_init=0.5, s_init=0.0)
            raise ValueError(f"Unknown norm_kind={norm_kind}")

        self.w_g = nn.Linear(d_model, d_model, bias=False)
        self.w_u = nn.Linear(d_model, d_model, bias=False)

        self.norm1 = _make_norm(d_model)
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = _make_norm(self.dh)
        self.k_norm = _make_norm(self.dh)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = _make_norm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

        # Active readout norm/activation (MUST be invoked before readout!)
        self.final_norm = _make_norm(d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        rs = self.res_scale
        for lin in (self.w_q, self.w_k, self.w_v, self.w_gate, self.w_up, self.w_g):
            nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(lin.in_features))
        for lin in (self.w_u, self.w_o, self.w_down):
            nn.init.normal_(lin.weight, mean=0.0, std=rs / math.sqrt(lin.in_features))

    def project_input(self, x0: Tensor) -> Tensor:
        return self.w_u(x0)

    def forward(
        self,
        h: Tensor,
        u_proj: Tensor,
        edge_bias: Tensor,
        f_cut: Tensor,
        eye: Tensor,
    ) -> Tensor:
        Bsz, A, d = h.shape
        h_in = h + torch.sigmoid(self.w_g(h)) * u_proj

        x1 = self.norm1(h_in)
        Q = self.q_norm(self.w_q(x1).reshape(Bsz, A, self.H, self.dh)).transpose(1, 2)
        K = self.k_norm(self.w_k(x1).reshape(Bsz, A, self.H, self.dh)).transpose(1, 2)
        V = self.w_v(x1).reshape(Bsz, A, self.H, self.dh).transpose(1, 2)
        a_out, _ = smooth_cutoff_attention(Q, K, V, edge_bias, f_cut, eye)
        h = h_in + self.w_o(a_out)

        x2 = self.norm2(h)
        h = h + self.w_down(F.silu(self.w_gate(x2)) * self.w_up(x2))
        return h

    def readout_state(self, h: Tensor) -> Tensor:
        """Apply active final_norm strictly before readout."""
        return self.final_norm(h)


class B1RMSNormMolBlock(_NormedTransformerMolBlock):
    """Fair Pre-RMSNorm Looped Molecular Transformer Block (active final_norm=RMSNorm)."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 56, res_scale: float = 0.25) -> None:
        super().__init__(d_model=d_model, n_heads=n_heads, d_ff=d_ff, norm_kind="rmsnorm", res_scale=res_scale)


class DyTMolBlock(_NormedTransformerMolBlock):
    """Fair Zero-LN DynamicTanh Looped Molecular Transformer Block (active final_norm=DynamicTanh)."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 56, res_scale: float = 0.25) -> None:
        super().__init__(d_model=d_model, n_heads=n_heads, d_ff=d_ff, norm_kind="dyt", res_scale=res_scale)


class DerfMolBlock(_NormedTransformerMolBlock):
    """Fair Zero-LN Derf Looped Molecular Transformer Block (active final_norm=Derf)."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 56, res_scale: float = 0.25) -> None:
        super().__init__(d_model=d_model, n_heads=n_heads, d_ff=d_ff, norm_kind="derf", res_scale=res_scale)


# ==============================================================================
# 8. Fair Conservative Graph Baselines: EGNN, SchNet, and LoopedEGNNOpt
# ==============================================================================

class _EGNNLayer(nn.Module):
    """Faithful smooth Satorras et al. (2021) EGNN layer with equivariant 3D coordinate update."""

    def __init__(self, d_h: int, d_msg: int, n_rbf: int, coord_step_scale: float = 0.05) -> None:
        super().__init__()
        self.coord_step_scale = float(coord_step_scale)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * d_h + n_rbf, d_msg),
            nn.SiLU(),
            nn.Linear(d_msg, d_msg),
            nn.SiLU(),
        )
        self.coord_mlp = nn.Sequential(
            nn.Linear(d_msg, max(12, d_msg // 2)),
            nn.SiLU(),
            nn.Linear(max(12, d_msg // 2), 1),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(d_h + d_msg, d_h),
            nn.SiLU(),
            nn.Linear(d_h, d_h),
        )
        # Small init on coord and node residual outputs for clean training
        nn.init.normal_(self.coord_mlp[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.coord_mlp[-1].bias)
        nn.init.normal_(self.node_mlp[-1].weight, mean=0.0, std=0.25 / math.sqrt(d_h))
        nn.init.zeros_(self.node_mlp[-1].bias)

    def forward(
        self,
        h: Tensor,
        x: Tensor,
        rbf_fn: GaussianRBF,
        r_cut: float,
    ) -> Tuple[Tensor, Tensor]:
        B, A, d = h.shape
        d_ij, f_cut, u_ij, _ = smooth_pairwise_geom(x, r_cut)
        rbf = rbf_fn(d_ij, f_cut)
        hi = h.unsqueeze(2).expand(B, A, A, d)
        hj = h.unsqueeze(1).expand(B, A, A, d)
        m_ij = self.edge_mlp(torch.cat((hi, hj, rbf), dim=-1)) * f_cut.unsqueeze(-1)

        # Symmetrized equivariant 3D coordinate update (exact COM conservation!)
        c_raw = self.coord_mlp(m_ij).squeeze(-1)  # [B, A, A]
        c_sym = 0.5 * (c_raw + c_raw.transpose(1, 2))
        w_ij = self.coord_step_scale * torch.tanh(c_sym) * f_cut
        dx = (w_ij.unsqueeze(-1) * u_ij).sum(dim=2)
        x_next = x + dx

        deg = f_cut.sum(dim=-1, keepdim=True) + 1.0
        agg = m_ij.sum(dim=2) / torch.sqrt(deg)
        h_next = h + self.node_mlp(torch.cat((h, agg), dim=-1))
        return h_next, x_next


class ConservativeEGNN(nn.Module):
    """4-layer smooth Conservative EGNN: E(R) = sum_i head(h_i^(L)), F = -grad_R E(R). ZERO LN."""

    def __init__(
        self,
        r_cut: float,
        n_layers: int = 4,
        d_h: int = 38,
        d_msg: int = 38,
        n_rbf: int = 16,
    ) -> None:
        super().__init__()
        self.r_cut = float(r_cut)
        self.d_h = int(d_h)
        self.rbf = GaussianRBF(r_cut=r_cut, n_rbf=n_rbf)
        self.z_emb = nn.Embedding(NUM_ATOM_TYPES, d_h)
        nn.init.normal_(self.z_emb.weight, mean=0.0, std=0.8)
        self.layers = nn.ModuleList(
            [_EGNNLayer(d_h=d_h, d_msg=d_msg, n_rbf=n_rbf) for _ in range(n_layers)]
        )
        self.energy_head = nn.Sequential(
            nn.Linear(d_h, d_h // 2),
            nn.SiLU(),
            nn.Linear(d_h // 2, 1),
        )
        self.e_bias = nn.Parameter(torch.zeros(1))

    def energy(self, R: Tensor, z_idx: Tensor) -> Tensor:
        B, A, _ = R.shape
        z_b = z_idx.unsqueeze(0).expand(B, -1) if z_idx.ndim == 1 else z_idx
        h = self.z_emb(z_b).to(R.dtype)
        x = R
        for layer in self.layers:
            h, x = layer(h, x, self.rbf, self.r_cut)
        e_atom = self.energy_head(h).squeeze(-1)  # [B, A]
        return e_atom.sum(dim=-1) + self.e_bias.to(R.dtype)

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


class _SchNetInteraction(nn.Module):
    """Smooth SchNet continuous-filter convolution interaction block (shifted-softplus, ZERO LN)."""

    def __init__(self, d_h: int, d_filter: int, n_rbf: int) -> None:
        super().__init__()
        self.lin_in = nn.Linear(d_h, d_filter)
        self.filter_lin1 = nn.Linear(n_rbf, d_filter)
        self.filter_lin2 = nn.Linear(d_filter, d_filter)
        self.lin_out1 = nn.Linear(d_filter, d_h)
        self.lin_out2 = nn.Linear(d_h, d_h)
        nn.init.normal_(self.lin_out2.weight, mean=0.0, std=0.25 / math.sqrt(d_h))
        nn.init.zeros_(self.lin_out2.bias)

    def forward(self, h: Tensor, rbf: Tensor, f_cut: Tensor) -> Tensor:
        # rbf already multiplied by f_cut; multiply filter by f_cut again to strictly vanish at r_cut
        W = self.filter_lin2(shifted_softplus(self.filter_lin1(rbf))) * f_cut.unsqueeze(-1)  # [B, A, A, d_f]
        x = self.lin_in(h)  # [B, A, d_f]
        v = (x.unsqueeze(1) * W).sum(dim=2)  # [B, A, d_f]
        deg = f_cut.sum(dim=-1, keepdim=True) + 1.0
        v = v / torch.sqrt(deg)
        dh = self.lin_out2(shifted_softplus(self.lin_out1(v)))
        return h + dh


class ConservativeSchNet(nn.Module):
    """4-layer smooth Conservative SchNet: E(R) = sum_i head(h_i^(L)), F = -grad_R E(R). ZERO LN."""

    def __init__(
        self,
        r_cut: float,
        n_layers: int = 4,
        d_h: int = 44,
        d_filter: int = 44,
        n_rbf: int = 16,
    ) -> None:
        super().__init__()
        self.r_cut = float(r_cut)
        self.d_h = int(d_h)
        self.rbf = GaussianRBF(r_cut=r_cut, n_rbf=n_rbf)
        self.z_emb = nn.Embedding(NUM_ATOM_TYPES, d_h)
        nn.init.normal_(self.z_emb.weight, mean=0.0, std=0.8)
        self.layers = nn.ModuleList(
            [_SchNetInteraction(d_h=d_h, d_filter=d_filter, n_rbf=n_rbf) for _ in range(n_layers)]
        )
        self.head_lin1 = nn.Linear(d_h, d_h // 2)
        self.head_lin2 = nn.Linear(d_h // 2, 1)
        self.e_bias = nn.Parameter(torch.zeros(1))

    def energy(self, R: Tensor, z_idx: Tensor) -> Tensor:
        B, A, _ = R.shape
        z_b = z_idx.unsqueeze(0).expand(B, -1) if z_idx.ndim == 1 else z_idx
        d_ij, f_cut, _, _ = smooth_pairwise_geom(R, self.r_cut)
        rbf = self.rbf(d_ij, f_cut)
        h = self.z_emb(z_b).to(R.dtype)
        for layer in self.layers:
            h = layer(h, rbf, f_cut)
        e_atom = self.head_lin2(shifted_softplus(self.head_lin1(h))).squeeze(-1)
        return e_atom.sum(dim=-1) + self.e_bias.to(R.dtype)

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


class SE3PairVectorHead(nn.Module):
    """Strictly antisymmetric SE(3)-equivariant central pair vector head.

    Produces v_i = sum_j s_ij * u_ij with s_ij = s_ji and u_ij = (R_i - R_j)/d_ij = -u_ji.
    Guarantees:
      - sum_i v_i === 0 (exact linear momentum / COM conservation)
      - sum_i R_i x v_i === 0 (exact angular momentum conservation)
      - Exact SO(3) equivariance and translation invariance.
    """

    def __init__(
        self,
        d_model: int,
        n_rbf: int = 16,
        d_pair: int = 24,
        max_mag: float = 0.25,
    ) -> None:
        super().__init__()
        self.max_mag = float(max_mag)
        self.proj_node = nn.Linear(d_model, d_pair, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_pair + n_rbf, d_pair),
            nn.SiLU(),
            nn.Linear(d_pair, 1),
        )
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        h_read: Tensor,
        rbf: Tensor,
        f_cut: Tensor,
        u_ij: Tensor,
    ) -> Tensor:
        B, A, _ = h_read.shape
        p = self.proj_node(h_read)  # [B, A, d_pair]
        pi = p.unsqueeze(2).expand(B, A, A, -1)
        pj = p.unsqueeze(1).expand(B, A, A, -1)
        # Strictly symmetric pair features: [pi + pj, (pi - pj)^2, rbf]
        feat = torch.cat((pi + pj, (pi - pj).pow(2), rbf), dim=-1)
        s_ij = self.max_mag * torch.tanh(self.mlp(feat).squeeze(-1)) * f_cut  # symmetric!
        # Enforce numerical symmetry to machine precision
        s_ij = 0.5 * (s_ij + s_ij.transpose(1, 2))
        return (s_ij.unsqueeze(-1) * u_ij).sum(dim=2)


class LoopedEGNNOpt(nn.Module):
    """Fair weight-tied SE(3)-equivariant looped EGNN coordinate optimizer for Candidate 3 (ZERO LN).

    Hardened for exact parity with Transformer looped baselines:
      - Identical MolGeometryEncoder (unit-RMS x0 + rbf + edge_bias).
      - Gated input anchor h_in = h + sigmoid(w_g(h)) * w_u(x_t) with res_scale = 0.25.
      - Satorras et al. (ICML 2021) soft edge-attention gate e_ij = sigmoid(edge_inf(m_ij)).
      - 1 / deg mean neighbor aggregation and res_scale = 0.25 residual initialization.
      - Identical SE3PairVectorHead (exact COM & SO(3) equivariance).
    """

    def __init__(
        self,
        r_cut: float,
        d_h: int = 64,
        d_msg: int = 62,
        n_heads: int = 4,
        n_rbf: int = 16,
        max_step: float = 0.25,
        res_scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.r_cut = float(r_cut)
        self.d_h = int(d_h)
        self.d_msg = int(d_msg)
        self.res_scale = float(res_scale)
        self.encoder = MolGeometryEncoder(d_model=d_h, n_heads=n_heads, r_cut=r_cut, n_rbf=n_rbf)
        self.w_g = nn.Linear(d_h, d_h, bias=False)
        self.w_u = nn.Linear(d_h, d_h, bias=False)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * d_h + n_rbf + n_heads, d_msg),
            nn.SiLU(),
            nn.Linear(d_msg, d_msg),
            nn.SiLU(),
        )
        self.edge_inf = nn.Linear(d_msg, 1)
        self.node_mlp = nn.Sequential(
            nn.Linear(d_h + d_msg, d_h),
            nn.SiLU(),
            nn.Linear(d_h, d_h),
        )
        self.disp_head = SE3PairVectorHead(d_model=d_h, n_rbf=n_rbf, d_pair=24, max_mag=max_step)
        nn.init.normal_(self.w_g.weight, mean=0.0, std=1.0 / math.sqrt(d_h))
        nn.init.normal_(self.w_u.weight, mean=0.0, std=res_scale / math.sqrt(d_h))
        nn.init.normal_(self.node_mlp[-1].weight, mean=0.0, std=res_scale / math.sqrt(d_h))
        nn.init.zeros_(self.node_mlp[-1].bias)

    def init_state(self, R0: Tensor, z_idx: Tensor) -> Tensor:
        x0, _, _, _, _, _, _ = self.encoder(R0, z_idx)
        return x0

    def step(self, R: Tensor, h: Tensor, z_idx: Tensor) -> Tuple[Tensor, Tensor]:
        B, A, d = h.shape
        x_t, edge_bias, rbf, _, f_cut, u_ij, _ = self.encoder(R, z_idx)
        h_in = h + torch.sigmoid(self.w_g(h)) * self.w_u(x_t)
        hi = h_in.unsqueeze(2).expand(B, A, A, d)
        hj = h_in.unsqueeze(1).expand(B, A, A, d)
        eb = edge_bias.permute(0, 2, 3, 1)  # [B, A, A, n_heads]
        m_ij = self.edge_mlp(torch.cat((hi, hj, rbf, eb), dim=-1))
        e_ij = torch.sigmoid(self.edge_inf(m_ij))
        m_ij = m_ij * e_ij * f_cut.unsqueeze(-1)
        deg = f_cut.sum(dim=-1, keepdim=True) + 1.0
        agg = m_ij.sum(dim=2) / deg
        h_next = h_in + self.node_mlp(torch.cat((h_in, agg), dim=-1))
        dR = self.disp_head(h_next, rbf, f_cut, u_ij)
        return R + dR, h_next


# ==============================================================================
# 9. Audits, Parameter Counting & EMA
# ==============================================================================

_FORBIDDEN_NORM_TYPES = (
    nn.LayerNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    RMSNorm,
)
if hasattr(nn, "RMSNorm"):
    _FORBIDDEN_NORM_TYPES = _FORBIDDEN_NORM_TYPES + (nn.RMSNorm,)


def audit_zero_ln(model: nn.Module) -> Tuple[bool, List[str]]:
    """Audit EVERY submodule in model.named_modules() for LayerNorm/RMSNorm/BatchNorm/GroupNorm."""
    found: List[str] = []
    for name, mod in model.named_modules():
        if isinstance(mod, _FORBIDDEN_NORM_TYPES):
            found.append(f"{name}:{type(mod).__name__}")
    return (len(found) == 0), found


def count_params(model: nn.Module, exclude_prefixes: Tuple[str, ...] = ("layer0", "pmf_base")) -> Dict[str, int]:
    """Return total trainable+frozen params and neural core params."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    neural = sum(
        p.numel()
        for n, p in model.named_parameters()
        if not any(n == pref or n.startswith(pref + ".") for pref in exclude_prefixes)
    )
    return {"total": int(total), "trainable": int(trainable), "neural": int(neural)}


class ModelEMA:
    """Exponential moving average strictly over trainable (requires_grad=True) parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        trainable_keys = {
            name for name, p in model.named_parameters() if p.requires_grad and p.is_floating_point()
        }
        self.shadow: Dict[str, Tensor] = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
            if k in trainable_keys
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def apply_to(self, model: nn.Module) -> Dict[str, Tensor]:
        backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}
        sd = model.state_dict()
        for k, v in self.shadow.items():
            sd[k].copy_(v)
        return backup

    def restore(self, model: nn.Module, backup: Dict[str, Tensor]) -> None:
        sd = model.state_dict()
        for k, v in backup.items():
            sd[k].copy_(v)


def make_adamw_param_groups(model: nn.Module, lr: float, weight_decay: float = 1e-4) -> List[Dict[str, Any]]:
    """Standard AdamW decay/no-decay parameter split (trainable params only)."""
    decay_p: List[nn.Parameter] = []
    nodecay_p: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in name or "norm" in name or "emb" in name:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    groups = []
    if decay_p:
        groups.append({"params": decay_p, "lr": lr, "weight_decay": weight_decay})
    if nodecay_p:
        groups.append({"params": nodecay_p, "lr": lr, "weight_decay": 0.0})
    return groups


# ==============================================================================
# 10. Symplectic FP64 Velocity Verlet Integrator & Exact Physics Metrics
# ==============================================================================

def verlet_nve_rollout(
    force_fn: Callable[[Tensor, Optional[Any]], Tuple[Tensor, Optional[Tensor], Optional[Any]]],
    R0: np.ndarray,
    V0: np.ndarray,
    masses: np.ndarray,
    dt_fs: float,
    n_steps: int,
    device: torch.device,
    init_state_fn: Optional[Callable[[Tensor], Any]] = None,
    batch_size: int = 32,
    record_stride: int = 1,
    ref_norm_step: int = 16,
) -> Dict[str, Any]:
    """True symplectic FP64 Velocity Verlet rollout.

    force_fn(R_fp64, state) -> (F_fp64 [B, A, 3], E_pot_fp64 [B] or None, next_state)
    Integrates (R, V) strictly in float64. Tracks shadow total energy E_tot(t) = E_pot(t) + KE(t)
    and optional recurrent state norm ||h_t|| / ||h_{ref_norm_step}||.
    """
    N_traj, A, _ = R0.shape
    n_rec = (n_steps // record_stride) + 1
    R_out = np.zeros((N_traj, n_rec, A, 3), dtype=np.float64)
    V_out = np.zeros((N_traj, n_rec, A, 3), dtype=np.float64)
    E_pot_out = np.full((N_traj, n_rec), np.nan, dtype=np.float64)
    KE_out = np.zeros((N_traj, n_rec), dtype=np.float64)
    norm_ref_list: List[float] = []
    norm_end_list: List[float] = []

    m_t = torch.tensor(masses, dtype=torch.float64, device=device).view(1, A, 1)
    m_row = m_t.squeeze(-1)  # [1, A]
    inv_m = (KCAL_CONV / m_t)  # [1, A, 1]

    for b0 in range(0, N_traj, batch_size):
        b1 = min(N_traj, b0 + batch_size)
        R = torch.tensor(R0[b0:b1], dtype=torch.float64, device=device)
        V = torch.tensor(V0[b0:b1], dtype=torch.float64, device=device)
        # Ensure exact zero COM velocity initially in FP64
        v_com = (V * m_t).sum(dim=1, keepdim=True) / m_t.sum()
        V = V - v_com

        state = init_state_fn(R) if init_state_fn is not None else None
        F_cur, E_cur, state = force_fn(R, state)
        a_cur = F_cur * inv_m

        R_out[b0:b1, 0] = R.detach().cpu().numpy()
        V_out[b0:b1, 0] = V.detach().cpu().numpy()
        KE0 = 0.5 * (m_row * (V * V).sum(dim=-1)).sum(dim=-1) / KCAL_CONV
        KE_out[b0:b1, 0] = KE0.detach().cpu().numpy()
        if E_cur is not None:
            E_pot_out[b0:b1, 0] = E_cur.detach().cpu().numpy()

        h_norm_ref: Optional[float] = None
        h_norm_last: Optional[float] = None

        rec_i = 1
        for step in range(1, n_steps + 1):
            V_half = V + 0.5 * dt_fs * a_cur
            R = R + dt_fs * V_half
            F_next, E_next, state = force_fn(R, state)
            a_next = F_next * inv_m
            V = V_half + 0.5 * dt_fs * a_next
            a_cur = a_next

            if isinstance(state, Tensor):
                cur_n = float(state.detach().float().norm(dim=-1).mean().item())
                if step == ref_norm_step:
                    h_norm_ref = cur_n
                h_norm_last = cur_n

            if step % record_stride == 0:
                R_out[b0:b1, rec_i] = R.detach().cpu().numpy()
                V_out[b0:b1, rec_i] = V.detach().cpu().numpy()
                ke_s = 0.5 * (m_row * (V * V).sum(dim=-1)).sum(dim=-1) / KCAL_CONV
                KE_out[b0:b1, rec_i] = ke_s.detach().cpu().numpy()
                if E_next is not None:
                    E_pot_out[b0:b1, rec_i] = E_next.detach().cpu().numpy()
                rec_i += 1

        if h_norm_ref is not None and h_norm_last is not None:
            norm_ref_list.append(h_norm_ref)
            norm_end_list.append(h_norm_last)

    has_epot = bool(np.all(np.isfinite(E_pot_out[:, 0])))
    out: Dict[str, Any] = {
        "R": R_out,
        "V": V_out,
        "KE": KE_out,
        "E_pot": E_pot_out if has_epot else None,
        "h_norm_ratio": (
            float(np.mean(norm_end_list) / max(1e-12, float(np.mean(norm_ref_list))))
            if norm_ref_list
            else None
        ),
    }
    return out


def kabsch_rmsd_batch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Exact Kabsch-aligned 3D RMSD between P and Q of shape [..., A, 3]. Guarantees kabsch <= pos."""
    orig_shape = P.shape[:-2]
    A = P.shape[-2]
    Pf = P.reshape(-1, A, 3).astype(np.float64)
    Qf = Q.reshape(-1, A, 3).astype(np.float64)
    Pc = Pf - Pf.mean(axis=1, keepdims=True)
    Qc = Qf - Qf.mean(axis=1, keepdims=True)
    H = np.einsum("nai,naj->nij", Pc, Qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("nij,njk->nik", Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))))
    D = np.broadcast_to(np.eye(3, dtype=np.float64), (len(Pf), 3, 3)).copy()
    D[:, 2, 2] = d
    R_opt = np.einsum("nij,njk,nkl->nil", Vt.transpose(0, 2, 1), D, U.transpose(0, 2, 1))
    P_rot = np.einsum("nai,nji->naj", Pc, R_opt)
    rmsd = np.sqrt(np.mean(np.sum((P_rot - Qc) ** 2, axis=-1), axis=-1))
    return rmsd.reshape(orig_shape)


def _bin_width_invariant_hr_l1(
    R_pred: np.ndarray,
    R_true: np.ndarray,
    r_max: float = 10.0,
    n_bins: int = 100,
) -> float:
    """Bin-width-invariant radial distribution L1 error: int |p_pred(r) - p_true(r)| dr in [0, 2]."""
    A = R_pred.shape[-2]
    ti, tj = np.triu_indices(A, k=1)
    dp = np.linalg.norm(R_pred[..., ti, :] - R_pred[..., tj, :], axis=-1).reshape(-1)
    dt = np.linalg.norm(R_true[..., ti, :] - R_true[..., tj, :], axis=-1).reshape(-1)
    edges = np.linspace(0.0, r_max, n_bins + 1)
    dr = edges[1] - edges[0]
    hp, _ = np.histogram(dp, bins=edges, density=False)
    ht, _ = np.histogram(dt, bins=edges, density=False)
    pp = hp.astype(np.float64) / max(1.0, float(hp.sum()) * dr)
    pt = ht.astype(np.float64) / max(1.0, float(ht.sum()) * dr)
    return float(np.sum(np.abs(pp - pt)) * dr)


def compute_vacf_metrics(
    V_pred: np.ndarray,
    V_true: np.ndarray,
    dt_fs: float,
    max_lag_fs: float = 100.0,
) -> Dict[str, float]:
    """Compute normalized velocity autocorrelation function (VACF) cosine & L1 error over [0, max_lag_fs]."""
    # V: [N_intact, T, A, 3]
    T = V_pred.shape[1]
    max_lag = min(int(round(max_lag_fs / dt_fs)), T // 2)
    if max_lag < 2:
        return {"vacf_cos": float("nan"), "vacf_l1": float("nan")}

    def _vacf(V: np.ndarray) -> np.ndarray:
        c = np.zeros(max_lag + 1, dtype=np.float64)
        v0 = float(np.mean(np.sum(V * V, axis=-1)))
        if v0 <= 1e-18:
            return c
        c[0] = 1.0
        for lag in range(1, max_lag + 1):
            dot = np.sum(V[:, :-lag] * V[:, lag:], axis=-1)
            c[lag] = float(np.mean(dot)) / v0
        return c

    cp = _vacf(V_pred)
    ct = _vacf(V_true)
    cos_sim = float(np.dot(cp, ct) / (np.linalg.norm(cp) * np.linalg.norm(ct) + 1e-12))
    l1_err = float(np.mean(np.abs(cp - ct)))
    return {"vacf_cos": cos_sim, "vacf_l1": l1_err}


def compute_at_at_wc_metrics(
    R_pred: np.ndarray,
    R_true: np.ndarray,
    mol: Dict[str, Any],
    intact: np.ndarray,
    ke_ratio_late: Optional[float],
    fluct_ratio: Optional[float],
) -> Dict[str, Any]:
    """Compute AT-AT Watson-Crick H-bond metrics (full-atom H...A OR heavy-atom D...A).

    Strictly returns None for geometric metrics when n_intact == 0.
    """
    topo = mol["topo"]
    hbs = topo["hbonds"]
    if not hbs:
        return {}

    n_total = int(len(intact))
    n_intact = int(intact.sum())
    heavy = bool(mol["heavy_only"])
    out: Dict[str, Any] = {
        "mode": "heavy_DA" if heavy else "full_HA",
        "n_hbonds": len(hbs),
        "n_intact": n_intact,
        "n_total": n_total,
        "per_hbond": [],
        "com_sep": {},
    }
    if n_intact == 0:
        out.update({
            "mean_wc_mae_A": None,
            "min_intact_frac_ratio": None,
            "max_within_bp_com_mae_A": None,
            "inter_bp_com_mae_A": None,
            "thermal_gate_pass": False,
            "gate_pass": False,
        })
        return out

    Rp_i = R_pred[intact]
    Rt_i = R_true[intact]
    maes: List[float] = []
    mean_errs: List[float] = []
    frac_ratios: List[float] = []

    for hb in hbs:
        di, ai, hi = hb["donor"], hb["acc"], hb["h"]
        dda_p = np.linalg.norm(Rp_i[:, 1:, di] - Rp_i[:, 1:, ai], axis=-1)
        dda_t = np.linalg.norm(Rt_i[:, 1:, di] - Rt_i[:, 1:, ai], axis=-1)
        if not heavy and hi is not None:
            d_p = np.linalg.norm(Rp_i[:, 1:, hi] - Rp_i[:, 1:, ai], axis=-1)
            d_t = np.linalg.norm(Rt_i[:, 1:, hi] - Rt_i[:, 1:, ai], axis=-1)
            lo, hi_b = 1.5, 2.5
        else:
            d_p, d_t = dda_p, dda_t
            lo, hi_b = 2.4, 3.5

        mae = float(np.abs(d_p - d_t).mean())
        merr = abs(float(d_p.mean() - d_t.mean()))
        fp = float(((d_p >= lo) & (d_p <= hi_b)).mean())
        ft = float(((d_t >= lo) & (d_t <= hi_b)).mean())
        maes.append(mae)
        mean_errs.append(merr)
        frac_ratios.append(fp / max(1e-6, ft))
        out["per_hbond"].append({
            "label": hb["label"],
            "d_mean_pred": round(float(d_p.mean()), 4),
            "d_mean_dft": round(float(d_t.mean()), 4),
            "d_mae_A": round(mae, 4),
            "d_da_mean_pred": round(float(dda_p.mean()), 4),
            "d_da_mean_dft": round(float(dda_t.mean()), 4),
            "frac_intact_pred": round(fp, 4),
            "frac_intact_dft": round(ft, 4),
        })

    # Base-pair COM separations
    comps = topo["components"]
    bps = topo["base_pairs"]
    masses = mol["masses"]

    def _com(Rarr: np.ndarray, idxs: List[int]) -> np.ndarray:
        m = masses[idxs][None, None, :, None]
        return (Rarr[:, 1:, idxs, :] * m).sum(axis=2) / m.sum()

    max_within = 0.0
    for bpi, bp in enumerate(bps):
        if len(bp) == 2:
            a0 = comps[bp[0]]["atoms"]
            a1 = comps[bp[1]]["atoms"]
            dc_p = np.linalg.norm(_com(Rp_i, a0) - _com(Rp_i, a1), axis=-1)
            dc_t = np.linalg.norm(_com(Rt_i, a0) - _com(Rt_i, a1), axis=-1)
            mae_c = float(np.abs(dc_p - dc_t).mean())
            max_within = max(max_within, mae_c)
            out["com_sep"][f"within_bp{bpi}"] = round(mae_c, 4)

    inter_mae = None
    if len(bps) == 2:
        g0 = [a for ci in bps[0] for a in comps[ci]["atoms"]]
        g1 = [a for ci in bps[1] for a in comps[ci]["atoms"]]
        dc_p = np.linalg.norm(_com(Rp_i, g0) - _com(Rp_i, g1), axis=-1)
        dc_t = np.linalg.norm(_com(Rt_i, g0) - _com(Rt_i, g1), axis=-1)
        inter_mae = float(np.abs(dc_p - dc_t).mean())
        out["com_sep"]["inter_bp_stacked"] = round(inter_mae, 4)

    thermal_ok = bool(
        ke_ratio_late is not None
        and fluct_ratio is not None
        and (0.75 <= ke_ratio_late <= 1.35)
        and (0.65 <= fluct_ratio <= 1.50)
    )
    geom_ok = bool(
        (n_intact == n_total)
        and all(e < 0.30 for e in mean_errs)
        and all(r >= 0.85 for r in frac_ratios)
        and (max_within < 0.50)
    )
    out.update({
        "mean_wc_mae_A": round(float(np.mean(maes)), 4),
        "min_intact_frac_ratio": round(float(np.min(frac_ratios)), 4),
        "max_within_bp_com_mae_A": round(float(max_within), 4),
        "inter_bp_com_mae_A": round(float(inter_mae), 4) if inter_mae is not None else None,
        "thermal_gate_pass": thermal_ok,
        "gate_pass_geom_only": geom_ok,
        "gate_pass": bool(geom_ok and thermal_ok),
    })
    return out


def evaluate_md_rollout(
    rollout: Dict[str, Any],
    R_true: np.ndarray,
    V_true: np.ndarray,
    mol: Dict[str, Any],
    record_stride: int = 1,
) -> Dict[str, Any]:
    """Compute exact MD rollout physics metrics with strict thermal gate & zero survivorship hiding."""
    Rp = rollout["R"]  # [B, T_rec, A, 3]
    Vp = rollout["V"]
    KEp = rollout["KE"]  # [B, T_rec]
    Epot = rollout.get("E_pot", None)

    Rt = R_true[:, ::record_stride, :, :]
    Vt = V_true[:, ::record_stride, :, :]
    B, T_rec, A, _ = Rp.shape
    masses = mol["masses"]
    m_sum = masses.sum()
    bi = mol["topo"]["bond_i"]
    bj = mol["topo"]["bond_j"]

    # COM-centered coordinates for explosion & structural checks
    com_p = (Rp * masses[None, None, :, None]).sum(axis=2, keepdims=True) / m_sum
    com_t = (Rt * masses[None, None, :, None]).sum(axis=2, keepdims=True) / m_sum
    Rp_c = Rp - com_p
    Rt_c = Rt - com_t

    com_drift_all = np.linalg.norm(com_p[:, :, 0, :] - com_p[:, :1, 0, :], axis=-1)

    # Explosion criteria: NaN/Inf OR internal displacement > 10 A OR covalent bond outside [0.4, 3.5] A
    has_nan = ~np.all(np.isfinite(Rp), axis=(1, 2, 3)) | ~np.all(np.isfinite(Vp), axis=(1, 2, 3))
    int_disp = np.linalg.norm(Rp_c - Rp_c[:, :1, :, :], axis=-1)
    max_int_disp = np.where(has_nan, np.inf, np.max(int_disp, axis=(1, 2)))
    if len(bi) > 0:
        b_len = np.linalg.norm(Rp[:, :, bi, :] - Rp[:, :, bj, :], axis=-1)
        b_min = np.where(has_nan, 0.0, np.min(b_len, axis=(1, 2)))
        b_max = np.where(has_nan, np.inf, np.max(b_len, axis=(1, 2)))
        bond_bad = (b_min < 0.4) | (b_max > 3.5)
    else:
        bond_bad = np.zeros(B, dtype=bool)

    exploded = has_nan | (max_int_disp > 10.0) | bond_bad
    intact = ~exploded
    n_intact = int(intact.sum())
    explosion_pct = float(100.0 * exploded.mean())

    out: Dict[str, Any] = {
        "n_total": int(B),
        "n_intact": n_intact,
        "explosion_pct": round(explosion_pct, 2),
        "h_norm_ratio": rollout.get("h_norm_ratio", None),
    }

    if n_intact == 0:
        out.update({
            "pos_rmsd_3d_A": None,
            "kabsch_rmsd_3d_A": None,
            "h_r_l1": None,
            "ke_ratio_late": None,
            "fluct_ratio": None,
            "thermal_gate_pass": False,
            "dE_rel": None,
            "dE_std_per_atom": None,
            "com_pos_drift_A": None,
            "vacf_cos": None,
            "vacf_l1": None,
        })
        if mol["topo"]["hbonds"]:
            out["at_at_wc"] = compute_at_at_wc_metrics(Rp_c, Rt_c, mol, intact, None, None)
        return out

    Rp_i = Rp_c[intact]
    Rt_i = Rt_c[intact]
    Vp_i = Vp[intact]
    Vt_i = Vt[intact]

    # 3D position RMSD (COM-centered) & Kabsch RMSD (strictly kabsch <= pos)
    pos_rmsd = np.sqrt(np.mean(np.sum((Rp_i[:, 1:] - Rt_i[:, 1:]) ** 2, axis=-1), axis=-1))
    kab_rmsd = kabsch_rmsd_batch(Rp_i[:, 1:], Rt_i[:, 1:])
    pos_rmsd_mean = float(pos_rmsd.mean())
    kab_rmsd_mean = float(kab_rmsd.mean())
    assert kab_rmsd_mean <= pos_rmsd_mean + 1e-9, f"Kabsch ({kab_rmsd_mean}) > Pos ({pos_rmsd_mean})!"

    # Bin-width-invariant h(r) L1
    hr_l1 = _bin_width_invariant_hr_l1(Rp_i[:, 1:], Rt_i[:, 1:], r_max=10.0, n_bins=100)

    # Late-half KE ratio & KE fluctuation ratio
    half = max(1, T_rec // 2)
    ke_p_late = KEp[intact, half:]
    ke_t_all = 0.5 * (masses[None, None, :] * (Vt_i ** 2).sum(axis=-1)).sum(axis=-1) / KCAL_CONV
    ke_t_late = ke_t_all[:, half:]

    ke_ratio_late = float(ke_p_late.mean() / max(1e-12, float(ke_t_late.mean())))
    # Within-trajectory temporal KE fluctuation (mean over intact trajectories of std_t(KE))
    std_p = float(np.mean(np.std(ke_p_late, axis=1, ddof=1))) if ke_p_late.shape[1] > 1 else 0.0
    std_t = float(np.mean(np.std(ke_t_late, axis=1, ddof=1))) if ke_t_late.shape[1] > 1 else 1e-12
    fluct_ratio = float(std_p / max(1e-12, std_t))
    thermal_pass = bool((0.75 <= ke_ratio_late <= 1.35) and (0.65 <= fluct_ratio <= 1.50))

    # Shadow total-energy conservation (for conservative models)
    dE_rel = None
    dE_std_per_atom = None
    if Epot is not None:
        E_tot = Epot[intact] + KEp[intact]
        E_tot0 = E_tot[:, :1]
        KE0 = np.maximum(1e-12, KEp[intact, :1])
        dE_rel = float(np.mean(np.max(np.abs(E_tot - E_tot0), axis=1) / KE0[:, 0]))
        dE_std_per_atom = float(np.mean(np.std(E_tot, axis=1, ddof=1)) / float(A)) if T_rec > 1 else 0.0

    # COM position drift
    com_pos_drift = float(np.max(com_drift_all[intact]))

    # Velocity autocorrelation function (VACF)
    vacf = compute_vacf_metrics(Vp_i, Vt_i, dt_fs=mol["dt_fs"] * record_stride, max_lag_fs=100.0)

    out.update({
        "pos_rmsd_3d_A": round(pos_rmsd_mean, 5),
        "kabsch_rmsd_3d_A": round(kab_rmsd_mean, 5),
        "h_r_l1": round(hr_l1, 5),
        "ke_ratio_late": round(ke_ratio_late, 5),
        "fluct_ratio": round(fluct_ratio, 5),
        "thermal_gate_pass": thermal_pass,
        "dE_rel": round(dE_rel, 6) if dE_rel is not None else None,
        "dE_std_per_atom": round(dE_std_per_atom, 6) if dE_std_per_atom is not None else None,
        "com_pos_drift_A": float(com_pos_drift),
        "vacf_cos": round(vacf["vacf_cos"], 5),
        "vacf_l1": round(vacf["vacf_l1"], 5),
    })

    if mol["topo"]["hbonds"]:
        out["at_at_wc"] = compute_at_at_wc_metrics(
            Rp_c, Rt_c, mol, intact, ke_ratio_late, fluct_ratio
        )

    return out
