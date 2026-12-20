#!/usr/bin/env python3
"""prep_cand3_mmff.py: Exact RDKit MMFF94s dataset preprocessing and external Hamiltonian
evaluator for Candidate 3 (Iterative Zero-LN 3D Molecular Conformer Optimizer).

Runs cleanly inside .venv_tools (RDKit + NumPy + SciPy, zero PyTorch dependency).

Modes:
  1. --prep [--molecules uracil aspirin ac_ala3_nhme at_at]
     - Constructs verified RDKit Chem.Mol objects strictly from the lowest-energy training frame.
     - Asserts 100% atom-order match, 100% covalent bond-graph match, MMFFHasAllMoleculeParams == True,
       and strict chronological gap >= 2,000 frames between train/val/test.
     - Runs exact RDKit MMFF94s minimization (maxIts=2000, forceTol=1e-4) on:
         * train      (500 chronological 500 K DFT frames)
         * val        (100 chronological 500 K DFT frames)
         * test_dft   (100 chronological 500 K DFT frames)
         * test_noisy (100 harder distorted frames: R_test_dft + N(0, 0.25^2 A))
     - Saves data_cand3/<mol>_mmff.npz and data_cand3/<mol>_template.mol.

  2. --eval-npz <pred_npz> --molecule <mol> --split <test_dft|test_noisy> --out-json <json_path>
     - Evaluates every predicted geometry R^(T) under the EXACT external RDKit MMFF94s Hamiltonian
       (Delta E, ||F_MMFF||_rms, Kabsch RMSD to R*, bond validity %, conv frac < 1.0 kcal/mol,
        step residual, norm ratio, and first-step alignment with exact MMFF & DFT forces).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdDetermineBonds
from rdkit.Geometry import Point3D
from scipy.optimize import minimize

Z_SYM: Dict[int, str] = {1: "H", 6: "C", 7: "N", 8: "O"}
MASS_MAP: Dict[int, float] = {1: 1.00794, 6: 12.0107, 7: 14.0067, 8: 15.9994}
COV_RADIUS: Dict[int, float] = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66}

# Identical chronological split boundaries to common_models.py (gap >= 2,000 frames!)
DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "uracil": {
        "path": os.path.join(os.environ.get("MD_DATA_DIR", "./data"), "md17_uracil.npz"),
        "train_block": (0, 60000),
        "val_block": (62000, 82000),
        "test_block": (84000, 133770),
    },
    "aspirin": {
        "path": os.path.join(os.environ.get("MD_DATA_DIR", "./data"), "md17_aspirin.npz"),
        "train_block": (0, 100000),
        "val_block": (102000, 132000),
        "test_block": (134000, 211762),
    },
    "ac_ala3_nhme": {
        "path": os.path.join(os.environ.get("MD_DATA_DIR", "./data"), "md22_Ac-Ala3-NHMe.npz"),
        "train_block": (0, 45000),
        "val_block": (47000, 61000),
        "test_block": (63000, 85109),
    },
    "at_at": {
        "path": os.path.join(os.environ.get("MD_DATA_DIR", "./data"), "md22_AT-AT.npz"),
        "train_block": (0, 6000),
        "val_block": (8000, 11500),
        "test_block": (13500, 20001),
    },
}

DATA_DIR = Path(__file__).resolve().parent / "data_cand3"


# ==============================================================================
# 1. Exact Kabsch Alignment & RDKit Helpers
# ==============================================================================

def geom_center(R: np.ndarray) -> np.ndarray:
    """Subtract unweighted geometric centroid (preserved identically by sum_i dR_i = 0 updates)."""
    return R - R.mean(axis=-2, keepdims=True)


def kabsch_align_single(P: np.ndarray, Q: np.ndarray, masses: np.ndarray) -> Tuple[np.ndarray, float]:
    """Rigidly align P onto Q (both [A, 3]) in geometric-centroid frame via proper rotation det=+1."""
    Pm = geom_center(P.astype(np.float64))
    Qm = geom_center(Q.astype(np.float64))
    H = Pm.T @ Qm
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.eye(3, dtype=np.float64)
    D[2, 2] = d
    R_opt = Vt.T @ D @ U.T
    P_aligned = Pm @ R_opt.T
    rmsd = float(np.sqrt(np.mean(np.sum((P_aligned - Qm) ** 2, axis=-1))))
    return P_aligned, rmsd


def kabsch_rmsd_single(P: np.ndarray, Q: np.ndarray) -> float:
    Pm = P.astype(np.float64) - P.mean(axis=0, keepdims=True)
    Qm = Q.astype(np.float64) - Q.mean(axis=0, keepdims=True)
    H = Pm.T @ Qm
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.eye(3, dtype=np.float64)
    D[2, 2] = d
    R_opt = Vt.T @ D @ U.T
    P_rot = Pm @ R_opt.T
    return float(np.sqrt(np.mean(np.sum((P_rot - Qm) ** 2, axis=-1))))


def set_mol_coords(mol: Chem.Mol, coords: np.ndarray) -> None:
    conf = mol.GetConformer()
    for i in range(coords.shape[0]):
        conf.SetAtomPosition(i, Point3D(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])))


def get_mol_coords(mol: Chem.Mol) -> np.ndarray:
    conf = mol.GetConformer()
    A = mol.GetNumAtoms()
    out = np.zeros((A, 3), dtype=np.float64)
    for i in range(A):
        p = conf.GetAtomPosition(i)
        out[i, 0] = p.x
        out[i, 1] = p.y
        out[i, 2] = p.z
    return out


def build_verified_template_mol(
    molecule: str,
    R_tr: np.ndarray,
    E_tr: np.ndarray,
    z: np.ndarray,
) -> Tuple[Chem.Mol, Dict[str, Any]]:
    """Build exact RDKit Chem.Mol strictly from training frames and verify 100% atom & bond match."""
    A = len(z)
    # Distance-based covalent bond graph strictly from train frames (identical to common_models.py)
    D_tr = np.linalg.norm(R_tr[:, :, None, :] - R_tr[:, None, :, :], axis=-1)
    d_med = np.median(D_tr, axis=0)
    dist_bonds = set()
    for i in range(A):
        for j in range(i + 1, A):
            if d_med[i, j] < 1.25 * (COV_RADIUS[int(z[i])] + COV_RADIUS[int(z[j])]):
                dist_bonds.add((i, j))

    # Lowest-energy training frame gives the cleanest equilibrium geometry for bond-order perception
    idx_min = int(np.argmin(E_tr))
    R_ref = R_tr[idx_min]
    lines = [str(A), f"{molecule} train_min_idx={idx_min}"]
    for zi, xyz in zip(z, R_ref):
        lines.append(f"{Z_SYM[int(zi)]} {xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f}")
    mol = Chem.MolFromXYZBlock("\n".join(lines) + "\n")
    assert mol is not None, f"MolFromXYZBlock failed for {molecule}"
    rdDetermineBonds.DetermineBonds(mol, charge=0)
    Chem.SanitizeMol(mol)

    # Strict verification checks
    rd_z = [a.GetAtomicNum() for a in mol.GetAtoms()]
    atom_order_exact = (len(rd_z) == A) and (rd_z == z.tolist())
    assert atom_order_exact, f"Atom order mismatch for {molecule}: {rd_z} vs {z.tolist()}"

    rd_bonds = set()
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        rd_bonds.add((min(i, j), max(i, j)))
    bond_graph_exact = (rd_bonds == dist_bonds)
    assert bond_graph_exact, (
        f"Bond graph mismatch for {molecule}! RDKit-only={rd_bonds - dist_bonds}, "
        f"Dist-only={dist_bonds - rd_bonds}"
    )

    has_mmff = bool(AllChem.MMFFHasAllMoleculeParams(mol))
    assert has_mmff, f"MMFFHasAllMoleculeParams is False for {molecule}!"
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    assert props is not None, f"MMFFGetMoleculeProperties failed for {molecule}!"

    bond_list = sorted(rd_bonds)
    bond_i = np.array([i for i, _ in bond_list], dtype=np.int64)
    bond_j = np.array([j for _, j in bond_list], dtype=np.int64)
    bond_d0 = np.array([float(d_med[i, j]) for i, j in bond_list], dtype=np.float64)

    info = {
        "molecule": molecule,
        "A": A,
        "n_bonds": len(bond_list),
        "n_frags": len(Chem.GetMolFrags(mol)),
        "has_mmff": has_mmff,
        "atom_order_exact": atom_order_exact,
        "bond_graph_exact": bond_graph_exact,
        "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)),
        "bond_i": bond_i,
        "bond_j": bond_j,
        "bond_d0": bond_d0,
    }
    return mol, info


def minimize_batch_mmff94s(
    template_mol: Chem.Mol,
    R_batch: np.ndarray,
    masses: np.ndarray,
    max_iters: int = 2000,
    force_tol: float = 1e-4,
) -> Dict[str, np.ndarray]:
    """Run exact RDKit MMFF94s minimization on a batch of 3D conformers [N, A, 3]."""
    N, A, _ = R_batch.shape
    mol = Chem.Mol(template_mol)
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")

    R0_out = np.zeros((N, A, 3), dtype=np.float64)
    R_star_out = np.zeros((N, A, 3), dtype=np.float64)
    E0_out = np.zeros(N, dtype=np.float64)
    E_star_out = np.zeros(N, dtype=np.float64)
    F0_out = np.zeros((N, A, 3), dtype=np.float64)
    F0_rms_out = np.zeros(N, dtype=np.float64)
    F_star_rms_out = np.zeros(N, dtype=np.float64)
    conv_out = np.zeros(N, dtype=bool)
    time_ms_out = np.zeros(N, dtype=np.float64)

    for i in range(N):
        r0 = geom_center(R_batch[i].astype(np.float64))
        R0_out[i] = r0
        set_mol_coords(mol, r0)
        ff = AllChem.MMFFGetMoleculeForceField(
            mol, props, nonBondedThresh=100.0, ignoreInterfragInteractions=False
        )
        E0 = float(ff.CalcEnergy())
        g0 = np.asarray(ff.CalcGrad(), dtype=np.float64).reshape(A, 3)
        f0 = -g0
        E0_out[i] = E0
        F0_out[i] = f0
        F0_rms_out[i] = float(np.sqrt(np.mean(f0 ** 2)))

        t0 = time.perf_counter()
        status = ff.Minimize(maxIts=max_iters, forceTol=force_tol, energyTol=1e-6)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        E_star = float(ff.CalcEnergy())
        g_star = np.asarray(ff.CalcGrad(), dtype=np.float64).reshape(A, 3)
        f_star = -g_star
        r_star_raw = get_mol_coords(mol)
        r_star_aligned, _ = kabsch_align_single(r_star_raw, r0, masses)

        R_star_out[i] = r_star_aligned
        E_star_out[i] = E_star
        F_star_rms_out[i] = float(np.sqrt(np.mean(f_star ** 2)))
        conv_out[i] = (status == 0)
        time_ms_out[i] = dt_ms

    return {
        "R0": R0_out,
        "R_star": R_star_out,
        "E0_mmff": E0_out,
        "E_star_mmff": E_star_out,
        "F0_mmff": F0_out,
        "F0_mmff_rms": F0_rms_out,
        "F_star_mmff_rms": F_star_rms_out,
        "converged": conv_out,
        "time_ms": time_ms_out,
    }


def compute_basin_diversity(
    R0: np.ndarray,
    R_star: np.ndarray,
    E_star: np.ndarray,
    z: np.ndarray,
    cluster_thresh_A: float = 0.25,
    max_pair_sample: int = 150,
) -> Dict[str, Any]:
    """Quantify heavy-atom conformer basin diversity (clusters > 0.25 A, pairwise RMSD, R0->R* disp)."""
    heavy_mask = z > 1
    N = len(R_star)
    R_h = R_star[:, heavy_mask, :]
    R0_h = R0[:, heavy_mask, :]

    # Heavy-atom relaxation distance R0 -> R*
    relax_rmsd = np.array([kabsch_rmsd_single(R0_h[i], R_h[i]) for i in range(N)], dtype=np.float64)

    # Greedy heavy-atom conformer clustering at threshold cluster_thresh_A
    reps: List[np.ndarray] = []
    for i in range(N):
        ri = R_h[i]
        if all(kabsch_rmsd_single(ri, rep) > cluster_thresh_A for rep in reps):
            reps.append(ri)

    # Pairwise heavy-atom R* RMSD (exact on subsample up to max_pair_sample)
    sub_idx = np.linspace(0, N - 1, min(N, max_pair_sample), dtype=np.int64)
    pw_vals: List[float] = []
    for a_i in range(len(sub_idx)):
        for b_i in range(a_i + 1, len(sub_idx)):
            pw_vals.append(kabsch_rmsd_single(R_h[sub_idx[a_i]], R_h[sub_idx[b_i]]))
    pw_arr = np.array(pw_vals, dtype=np.float64) if pw_vals else np.zeros(1, dtype=np.float64)

    return {
        "n_confs": int(N),
        "n_heavy_clusters_gt_0.25A": int(len(reps)),
        "pw_Rstar_heavy_rmsd_mean_A": round(float(pw_arr.mean()), 4),
        "pw_Rstar_heavy_rmsd_max_A": round(float(pw_arr.max()), 4),
        "pw_Rstar_heavy_pct_gt_0.5A": round(100.0 * float((pw_arr > 0.5).mean()), 2),
        "relax_R0_to_Rstar_heavy_rmsd_mean_A": round(float(relax_rmsd.mean()), 4),
        "E_star_min": round(float(E_star.min()), 4),
        "E_star_max": round(float(E_star.max()), 4),
        "E_star_std": round(float(E_star.std()), 4),
    }


def compute_memorizer_baseline(
    train_R_star: np.ndarray,
    train_E_star: np.ndarray,
    train_F_star_rms: np.ndarray,
    eval_R_star: np.ndarray,
    eval_E_star: np.ndarray,
    z: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate trivial 1-template lowest-energy train-minimum memorizer on an eval split."""
    i_min = int(np.argmin(train_E_star))
    R_mem = train_R_star[i_min]
    E_mem = float(train_E_star[i_min])
    F_mem_rms = float(train_F_star_rms[i_min])
    heavy_mask = z > 1
    N = len(eval_R_star)

    mem_de = E_mem - eval_E_star
    mem_abs_de = np.abs(mem_de)
    mem_all_rmsd = np.array([kabsch_rmsd_single(R_mem, eval_R_star[i]) for i in range(N)], dtype=np.float64)
    mem_heavy_rmsd = np.array(
        [kabsch_rmsd_single(R_mem[heavy_mask], eval_R_star[i][heavy_mask]) for i in range(N)],
        dtype=np.float64,
    )
    conv_two_sided = (mem_abs_de < 1.0) & (F_mem_rms < 5.0)
    basin_ok = mem_heavy_rmsd < 0.25
    return {
        "train_template_idx": i_min,
        "train_template_E_mmff": round(E_mem, 4),
        "memorizer_heavy_rmsd": round(float(mem_heavy_rmsd.mean()), 5),
        "memorizer_all_atom_rmsd": round(float(mem_all_rmsd.mean()), 5),
        "memorizer_delta_E": round(float(mem_de.mean()), 4),
        "memorizer_abs_delta_E": round(float(mem_abs_de.mean()), 4),
        "memorizer_conv_pct": round(100.0 * float(conv_two_sided.mean()), 2),
        "memorizer_basin_fid_pct_lt_0.25A": round(100.0 * float(basin_ok.mean()), 2),
        "memorizer_conv_and_basin_pct": round(100.0 * float((conv_two_sided & basin_ok).mean()), 2),
    }


def _score_coords_against_mmff(
    template_mol: Chem.Mol,
    coords_batch: np.ndarray,
    R_star: np.ndarray,
    E_star: np.ndarray,
    z: np.ndarray,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    bond_d0: np.ndarray,
) -> Dict[str, Any]:
    """Score a [N, A, 3] conformer batch under exact MMFF94s (ignoreInterfragInteractions=False)."""
    N, A, _ = coords_batch.shape
    heavy_mask = z > 1
    ti, tj = np.triu_indices(A, k=1)
    mol = Chem.Mol(template_mol)
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    ff = AllChem.MMFFGetMoleculeForceField(
        mol, props, nonBondedThresh=100.0, ignoreInterfragInteractions=False
    )

    delta_E = np.full(N, np.nan, dtype=np.float64)
    f_rms = np.full(N, np.nan, dtype=np.float64)
    kab_all = np.full(N, np.nan, dtype=np.float64)
    kab_heavy = np.full(N, np.nan, dtype=np.float64)
    valid = np.zeros(N, dtype=bool)

    for i in range(N):
        ri = coords_batch[i].astype(np.float64)
        if not np.all(np.isfinite(ri)):
            continue
        bl = np.linalg.norm(ri[bond_i] - ri[bond_j], axis=-1)
        bonds_ok = bool(np.all((bl >= 0.65 * bond_d0) & (bl <= 1.45 * bond_d0)))
        all_d = np.linalg.norm(ri[ti] - ri[tj], axis=-1)
        valid[i] = bonds_ok and bool(np.all(all_d >= 0.50))
        pl = ri.reshape(-1).tolist()
        e_val = float(ff.CalcEnergy(pl))
        g_val = np.asarray(ff.CalcGrad(pl), dtype=np.float64).reshape(A, 3)
        delta_E[i] = e_val - float(E_star[i])
        f_rms[i] = float(np.sqrt(np.mean(g_val ** 2)))
        kab_all[i] = kabsch_rmsd_single(ri, R_star[i])
        kab_heavy[i] = kabsch_rmsd_single(ri[heavy_mask], R_star[i][heavy_mask])

    n_valid = int(valid.sum())
    if n_valid == 0:
        return {
            "bond_valid_pct": 0.0,
            "delta_E_mean_valid": None,
            "abs_delta_E_mean_valid": None,
            "f_mmff_rms_mean_valid": None,
            "kabsch_rmsd_mean_valid": None,
            "heavy_kabsch_rmsd_mean_valid": None,
            "conv_pct_lt_1kcal": 0.0,
            "basin_fid_pct_lt_0.25A": 0.0,
            "conv_and_basin_pct": 0.0,
        }
    conv_1 = valid & (np.abs(delta_E) < 1.0) & (f_rms < 5.0)
    basin_ok = valid & (kab_heavy < 0.25)
    return {
        "bond_valid_pct": round(100.0 * n_valid / N, 2),
        "delta_E_mean_valid": round(float(np.mean(delta_E[valid])), 4),
        "abs_delta_E_mean_valid": round(float(np.mean(np.abs(delta_E[valid]))), 4),
        "f_mmff_rms_mean_valid": round(float(np.mean(f_rms[valid])), 4),
        "kabsch_rmsd_mean_valid": round(float(np.mean(kab_all[valid])), 5),
        "heavy_kabsch_rmsd_mean_valid": round(float(np.mean(kab_heavy[valid])), 5),
        "conv_pct_lt_1kcal": round(100.0 * float(conv_1.sum()) / N, 2),
        "basin_fid_pct_lt_0.25A": round(100.0 * float(basin_ok.sum()) / N, 2),
        "conv_and_basin_pct": round(100.0 * float((conv_1 & basin_ok).sum()) / N, 2),
    }


def benchmark_classical_baselines(
    template_mol: Chem.Mol,
    R0_batch: np.ndarray,
    R_star_batch: np.ndarray,
    E_star_batch: np.ndarray,
    z: np.ndarray,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    bond_d0: np.ndarray,
    step_budgets: Tuple[int, ...] = (16, 32, 64, 128, 256, 2000),
) -> Dict[str, Any]:
    """Benchmark fair classical MMFF94s optimizers (all with ignoreInterfragInteractions=False):
      1. Single-thread RDKit MMFFOptimizeMolecule (step-matched 16..256 + full 2000)
      2. Multi-threaded C++ RDKit MMFFOptimizeMoleculeConfs(numThreads=0) (step-matched + full 2000)
      3. SciPy L-BFGS-B on exact analytical MMFF94s energy + gradient
    """
    N, A, _ = R0_batch.shape
    out: Dict[str, Any] = {
        "n_confs": int(N),
        "cpu_count": int(os.cpu_count() or 1),
        "rdkit_1thread_MMFFOptimizeMolecule": {},
        "rdkit_multithread_MMFFOptimizeMoleculeConfs": {},
        "scipy_lbfgsb_mmff94s": {},
    }

    # 1. Single-thread RDKit MMFFOptimizeMolecule (B=1 latency, step-matched & full)
    mol_1t = Chem.Mol(template_mol)
    for max_it in step_budgets:
        coords_out = np.zeros((N, A, 3), dtype=np.float64)
        conv_flags = np.zeros(N, dtype=bool)
        times_ms = np.zeros(N, dtype=np.float64)
        for i in range(N):
            set_mol_coords(mol_1t, R0_batch[i])
            t0 = time.perf_counter()
            status = AllChem.MMFFOptimizeMolecule(
                mol_1t,
                mmffVariant="MMFF94s",
                maxIters=int(max_it),
                nonBondedThresh=100.0,
                ignoreInterfragInteractions=False,
            )
            times_ms[i] = (time.perf_counter() - t0) * 1000.0
            conv_flags[i] = (status == 0)
            coords_out[i] = get_mol_coords(mol_1t)
        sc = _score_coords_against_mmff(
            template_mol, coords_out, R_star_batch, E_star_batch, z, bond_i, bond_j, bond_d0
        )
        sc["rdkit_status_conv_pct"] = round(100.0 * float(conv_flags.mean()), 2)
        sc["ms_per_conformer_B1_1thread"] = round(float(times_ms.mean()), 4)
        tag = "full_2000" if max_it == 2000 else f"maxIters_{max_it}"
        out["rdkit_1thread_MMFFOptimizeMolecule"][tag] = sc

    # 2. Multi-threaded C++ RDKit MMFFOptimizeMoleculeConfs(numThreads=0)
    for max_it in step_budgets:
        mol_mt = Chem.Mol(template_mol)
        mol_mt.RemoveAllConformers()
        for i in range(N):
            conf = Chem.Conformer(A)
            ri = R0_batch[i]
            for a_idx in range(A):
                conf.SetAtomPosition(a_idx, Point3D(float(ri[a_idx, 0]), float(ri[a_idx, 1]), float(ri[a_idx, 2])))
            mol_mt.AddConformer(conf, assignId=True)
        t0 = time.perf_counter()
        mt_res = AllChem.MMFFOptimizeMoleculeConfs(
            mol_mt,
            numThreads=0,
            maxIters=int(max_it),
            mmffVariant="MMFF94s",
            nonBondedThresh=100.0,
            ignoreInterfragInteractions=False,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        coords_mt = np.zeros((N, A, 3), dtype=np.float64)
        for i in range(N):
            conf = mol_mt.GetConformer(i)
            for a_idx in range(A):
                p = conf.GetAtomPosition(a_idx)
                coords_mt[i, a_idx] = (p.x, p.y, p.z)
        sc = _score_coords_against_mmff(
            template_mol, coords_mt, R_star_batch, E_star_batch, z, bond_i, bond_j, bond_d0
        )
        sc["rdkit_status_conv_pct"] = round(100.0 * float(np.mean([r[0] == 0 for r in mt_res])), 2)
        sc["ms_per_conformer_B100_multithread"] = round(total_ms / float(N), 4)
        tag = "full_2000" if max_it == 2000 else f"maxIters_{max_it}"
        out["rdkit_multithread_MMFFOptimizeMoleculeConfs"][tag] = sc

    # 3. SciPy L-BFGS-B on exact analytical MMFF94s energy + gradient (ignoreInterfragInteractions=False)
    mol_lb = Chem.Mol(template_mol)
    props_lb = AllChem.MMFFGetMoleculeProperties(mol_lb, mmffVariant="MMFF94s")
    ff_lb = AllChem.MMFFGetMoleculeForceField(
        mol_lb, props_lb, nonBondedThresh=100.0, ignoreInterfragInteractions=False
    )
    coords_lb = np.zeros((N, A, 3), dtype=np.float64)
    nits: List[int] = []
    nfevs: List[int] = []
    times_lb = np.zeros(N, dtype=np.float64)
    succ_lb = np.zeros(N, dtype=bool)

    def _fg(x: np.ndarray) -> Tuple[float, np.ndarray]:
        pl = x.tolist()
        return float(ff_lb.CalcEnergy(pl)), np.asarray(ff_lb.CalcGrad(pl), dtype=np.float64)

    for i in range(N):
        x0 = R0_batch[i].astype(np.float64).reshape(-1)
        t0 = time.perf_counter()
        res_lb = minimize(
            _fg,
            x0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 2000, "gtol": 1e-4, "ftol": 1e-10},
        )
        times_lb[i] = (time.perf_counter() - t0) * 1000.0
        coords_lb[i] = res_lb.x.reshape(A, 3)
        nits.append(int(res_lb.nit))
        nfevs.append(int(res_lb.nfev))
        succ_lb[i] = bool(res_lb.success)

    sc_lb = _score_coords_against_mmff(
        template_mol, coords_lb, R_star_batch, E_star_batch, z, bond_i, bond_j, bond_d0
    )
    sc_lb["scipy_success_pct"] = round(100.0 * float(succ_lb.mean()), 2)
    sc_lb["mean_nit"] = round(float(np.mean(nits)), 2)
    sc_lb["mean_nfev"] = round(float(np.mean(nfevs)), 2)
    sc_lb["ms_per_conformer"] = round(float(times_lb.mean()), 4)
    out["scipy_lbfgsb_mmff94s"] = sc_lb
    return out


def prep_molecule(
    molecule: str,
    n_train: int = 500,
    n_val: int = 100,
    n_test: int = 100,
    noise_sigma: float = 0.25,
    out_dir: Path = DATA_DIR,
) -> Dict[str, Any]:
    spec = DATASET_SPECS[molecule]
    data = np.load(spec["path"], allow_pickle=True)
    R_all = np.asarray(data["R"], dtype=np.float64)
    F_all = np.asarray(data["F"], dtype=np.float64)
    E_all = np.asarray(data["E"], dtype=np.float64).reshape(-1)
    z = np.asarray(data["z"], dtype=np.int64).reshape(-1)
    masses = np.array([MASS_MAP[int(zi)] for zi in z], dtype=np.float64)

    tr_s, tr_e = spec["train_block"]
    va_s, va_e = spec["val_block"]
    te_s, te_e = spec["test_block"]
    te_e = min(te_e, len(R_all))

    train_idx = np.linspace(tr_s + 1, tr_e - 2, n_train, dtype=np.int64)
    val_idx = np.linspace(va_s + 1, va_e - 2, n_val, dtype=np.int64)
    test_idx = np.linspace(te_s + 1, te_e - 2, n_test, dtype=np.int64)

    assert len(np.unique(train_idx)) == n_train
    assert len(np.unique(val_idx)) == n_val
    assert len(np.unique(test_idx)) == n_test
    assert int(train_idx.max()) + 2000 <= int(val_idx.min()), "Chronological train->val gap violation!"
    assert int(val_idx.max()) + 2000 <= int(test_idx.min()), "Chronological val->test gap violation!"
    assert len(set(train_idx.tolist()) & set(val_idx.tolist())) == 0
    assert len(set(train_idx.tolist()) & set(test_idx.tolist())) == 0
    assert len(set(val_idx.tolist()) & set(test_idx.tolist())) == 0

    mol, ginfo = build_verified_template_mol(molecule, R_all[train_idx], E_all[train_idx], z)

    rng = np.random.default_rng(12345 + len(z))
    R_test_dft = R_all[test_idx]
    R_test_noisy = R_test_dft + rng.normal(0.0, noise_sigma, size=R_test_dft.shape)

    t0 = time.perf_counter()
    tr_res = minimize_batch_mmff94s(mol, R_all[train_idx], masses)
    va_res = minimize_batch_mmff94s(mol, R_all[val_idx], masses)
    te_dft_res = minimize_batch_mmff94s(mol, R_test_dft, masses)
    te_noisy_res = minimize_batch_mmff94s(mol, R_test_noisy, masses)
    prep_min_sec = time.perf_counter() - t0

    # Multi-basin diversity & 1-template memorizer diagnostics
    diversity = {
        "train": compute_basin_diversity(tr_res["R0"], tr_res["R_star"], tr_res["E_star_mmff"], z),
        "val": compute_basin_diversity(va_res["R0"], va_res["R_star"], va_res["E_star_mmff"], z),
        "test_dft": compute_basin_diversity(te_dft_res["R0"], te_dft_res["R_star"], te_dft_res["E_star_mmff"], z),
        "test_noisy": compute_basin_diversity(te_noisy_res["R0"], te_noisy_res["R_star"], te_noisy_res["E_star_mmff"], z),
    }
    memorizer = {
        "val": compute_memorizer_baseline(
            tr_res["R_star"], tr_res["E_star_mmff"], tr_res["F_star_mmff_rms"],
            va_res["R_star"], va_res["E_star_mmff"], z,
        ),
        "test_dft": compute_memorizer_baseline(
            tr_res["R_star"], tr_res["E_star_mmff"], tr_res["F_star_mmff_rms"],
            te_dft_res["R_star"], te_dft_res["E_star_mmff"], z,
        ),
        "test_noisy": compute_memorizer_baseline(
            tr_res["R_star"], tr_res["E_star_mmff"], tr_res["F_star_mmff_rms"],
            te_noisy_res["R_star"], te_noisy_res["E_star_mmff"], z,
        ),
    }

    # Fair classical external baselines (1-thread step-matched, multithread C++, SciPy L-BFGS-B)
    t_cl0 = time.perf_counter()
    classical = {
        "test_dft": benchmark_classical_baselines(
            mol, te_dft_res["R0"], te_dft_res["R_star"], te_dft_res["E_star_mmff"],
            z, ginfo["bond_i"], ginfo["bond_j"], ginfo["bond_d0"],
        ),
        "test_noisy": benchmark_classical_baselines(
            mol, te_noisy_res["R0"], te_noisy_res["R_star"], te_noisy_res["E_star_mmff"],
            z, ginfo["bond_i"], ginfo["bond_j"], ginfo["bond_d0"],
        ),
    }
    classical_sec = time.perf_counter() - t_cl0
    total_sec = time.perf_counter() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    mol_path = out_dir / f"{molecule}_template.mol"
    mol_path.write_text(Chem.MolToMolBlock(mol))

    npz_path = out_dir / f"{molecule}_mmff.npz"
    save_dict: Dict[str, Any] = {
        "z": z,
        "masses": masses,
        "bond_i": ginfo["bond_i"],
        "bond_j": ginfo["bond_j"],
        "bond_d0": ginfo["bond_d0"],
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "test_dft_F_dft": F_all[test_idx],
        "noise_sigma": np.array(noise_sigma, dtype=np.float64),
    }
    for prefix, res in [
        ("train", tr_res),
        ("val", va_res),
        ("test_dft", te_dft_res),
        ("test_noisy", te_noisy_res),
    ]:
        for k, v in res.items():
            save_dict[f"{prefix}_{k}"] = v
    np.savez_compressed(npz_path, **save_dict)

    summary = {
        "molecule": molecule,
        "A": ginfo["A"],
        "n_bonds": ginfo["n_bonds"],
        "n_frags": ginfo["n_frags"],
        "ignore_interfrag_interactions": False,
        "has_mmff": ginfo["has_mmff"],
        "atom_order_exact": ginfo["atom_order_exact"],
        "bond_graph_exact": ginfo["bond_graph_exact"],
        "smiles": ginfo["smiles"],
        "train_block": list(spec["train_block"]),
        "val_block": list(spec["val_block"]),
        "test_block": [te_s, te_e],
        "gap_train_val": int(val_idx.min() - train_idx.max()),
        "gap_val_test": int(test_idx.min() - val_idx.max()),
        "train_conv_pct": round(100.0 * float(tr_res["converged"].mean()), 2),
        "val_conv_pct": round(100.0 * float(va_res["converged"].mean()), 2),
        "test_dft_conv_pct": round(100.0 * float(te_dft_res["converged"].mean()), 2),
        "test_dft_E0_minus_Estar_mean": round(float((te_dft_res["E0_mmff"] - te_dft_res["E_star_mmff"]).mean()), 3),
        "test_dft_F0_rms_mean": round(float(te_dft_res["F0_mmff_rms"].mean()), 3),
        "test_dft_Fstar_rms_mean": round(float(te_dft_res["F_star_mmff_rms"].mean()), 5),
        "test_dft_mmff_ms_per_conf": round(float(te_dft_res["time_ms"].mean()), 3),
        "test_noisy_conv_pct": round(100.0 * float(te_noisy_res["converged"].mean()), 2),
        "test_noisy_E0_minus_Estar_mean": round(float((te_noisy_res["E0_mmff"] - te_noisy_res["E_star_mmff"]).mean()), 3),
        "test_noisy_F0_rms_mean": round(float(te_noisy_res["F0_mmff_rms"].mean()), 3),
        "test_noisy_Fstar_rms_mean": round(float(te_noisy_res["F_star_mmff_rms"].mean()), 5),
        "test_noisy_mmff_ms_per_conf": round(float(te_noisy_res["time_ms"].mean()), 3),
        "basin_diversity": diversity,
        "memorizer_1template_baseline": memorizer,
        "classical_baselines": classical,
        "prep_min_sec": round(prep_min_sec, 2),
        "classical_bench_sec": round(classical_sec, 2),
        "prep_sec": round(total_sec, 2),
        "npz_path": str(npz_path),
        "mol_path": str(mol_path),
    }
    (out_dir / f"{molecule}_prep_summary.json").write_text(json.dumps(summary, indent=2))
    cl_mt = classical["test_dft"]["rdkit_multithread_MMFFOptimizeMoleculeConfs"]["full_2000"]["ms_per_conformer_B100_multithread"]
    cl_lb = classical["test_dft"]["scipy_lbfgsb_mmff94s"]["ms_per_conformer"]
    print(
        f"[PREP CAND3] {molecule:12s} | A={ginfo['A']:2d} frags={ginfo['n_frags']} "
        f"| tr_clusters={diversity['train']['n_heavy_clusters_gt_0.25A']:2d} te_clusters={diversity['test_dft']['n_heavy_clusters_gt_0.25A']:2d} "
        f"| 1T={summary['test_dft_mmff_ms_per_conf']:.2f}ms MT={cl_mt:.2f}ms LBFGS={cl_lb:.2f}ms "
        f"| mem_hRMSD={memorizer['test_dft']['memorizer_heavy_rmsd']:.3f}A"
    )
    return summary


# ==============================================================================
# 2. Exact External RDKit MMFF94s Evaluator for Predicted Conformer Trajectories
# ==============================================================================

def eval_mmff_batch(
    molecule: str,
    pred_npz_path: Path,
    split: str = "test_dft",
    data_dir: Path = DATA_DIR,
) -> Dict[str, Any]:
    """Evaluate predicted geometries R^(T) under the EXACT external RDKit MMFF94s Hamiltonian."""
    mol_path = data_dir / f"{molecule}_template.mol"
    ref_npz = np.load(data_dir / f"{molecule}_mmff.npz")
    pred_npz = np.load(pred_npz_path)

    mol = Chem.MolFromMolBlock(mol_path.read_text(), removeHs=False)
    assert mol is not None
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")

    R0 = ref_npz[f"{split}_R0"]
    R_star = ref_npz[f"{split}_R_star"]
    E_star = ref_npz[f"{split}_E_star_mmff"]
    E0_mmff = ref_npz[f"{split}_E0_mmff"]
    F0_mmff = ref_npz[f"{split}_F0_mmff"]
    F_star_rms = ref_npz[f"{split}_F_star_mmff_rms"]
    mmff_ms = float(ref_npz[f"{split}_time_ms"].mean())
    mmff_conv_pct = float(100.0 * ref_npz[f"{split}_converged"].mean())
    z = ref_npz["z"].astype(np.int64)
    heavy_mask = z > 1
    bond_i = ref_npz["bond_i"]
    bond_j = ref_npz["bond_j"]
    bond_d0 = ref_npz["bond_d0"]
    N, A, _ = R0.shape

    # 1-template train-minimum memorizer baseline on this split (exposes any template memorization!)
    memorizer_stats = compute_memorizer_baseline(
        ref_npz["train_R_star"],
        ref_npz["train_E_star_mmff"],
        ref_npz["train_F_star_mmff_rms"],
        R_star,
        E_star,
        z,
    )

    # Track 3B: zero-circularity initial relaxation step cosine vs exact MMFF94s & exact DFT forces
    first_step_stats: Dict[str, Any] = {}
    if "R_step1" in pred_npz:
        dR1 = pred_npz["R_step1"].astype(np.float64) - R0
        num_m = np.sum(dR1 * F0_mmff, axis=(1, 2))
        den_m = np.linalg.norm(dR1.reshape(N, -1), axis=1) * np.linalg.norm(F0_mmff.reshape(N, -1), axis=1) + 1e-12
        first_step_stats["first_step_mmff_force_cos"] = round(float(np.mean(num_m / den_m)), 5)
        if split == "test_dft" and "test_dft_F_dft" in ref_npz:
            F_dft = ref_npz["test_dft_F_dft"]
            num_d = np.sum(dR1 * F_dft, axis=(1, 2))
            den_d = np.linalg.norm(dR1.reshape(N, -1), axis=1) * np.linalg.norm(F_dft.reshape(N, -1), axis=1) + 1e-12
            first_step_stats["first_step_dft_force_cos"] = round(float(np.mean(num_d / den_d)), 5)

    # Identify all T horizons stored in pred_npz
    T_list = sorted(
        int(k.split("R_hat_T")[1]) for k in pred_npz.files if k.startswith("R_hat_T")
    )

    per_T: Dict[str, Any] = {}
    ti, tj = np.triu_indices(A, k=1)

    for T in T_list:
        R_hat = pred_npz[f"R_hat_T{T}"].astype(np.float64)
        R_prev = pred_npz[f"R_hat_prev_T{T}"].astype(np.float64) if f"R_hat_prev_T{T}" in pred_npz else None
        norm_ratio = float(pred_npz[f"norm_ratio_T{T}"]) if f"norm_ratio_T{T}" in pred_npz else None
        ms_per_conf = float(pred_npz[f"ms_per_conf_T{T}"]) if f"ms_per_conf_T{T}" in pred_npz else None
        ms_b100 = float(pred_npz[f"ms_per_conf_B100_T{T}"]) if f"ms_per_conf_B100_T{T}" in pred_npz else ms_per_conf
        ms_b1 = float(pred_npz[f"ms_per_conf_B1_T{T}"]) if f"ms_per_conf_B1_T{T}" in pred_npz else None

        e_mmff = np.full(N, np.nan, dtype=np.float64)
        delta_E = np.full(N, np.nan, dtype=np.float64)
        f_rms = np.full(N, np.nan, dtype=np.float64)
        kab_rmsd = np.full(N, np.nan, dtype=np.float64)
        heavy_kab_rmsd = np.full(N, np.nan, dtype=np.float64)
        step_resid = np.full(N, np.nan, dtype=np.float64)
        valid = np.zeros(N, dtype=bool)

        for i in range(N):
            ri = R_hat[i]
            if not np.all(np.isfinite(ri)):
                continue
            # Check covalent bond validity [0.65*d0, 1.45*d0] and no severe non-bonded clash < 0.5 A
            bl = np.linalg.norm(ri[bond_i] - ri[bond_j], axis=-1)
            bonds_ok = bool(np.all((bl >= 0.65 * bond_d0) & (bl <= 1.45 * bond_d0)))
            all_d = np.linalg.norm(ri[ti] - ri[tj], axis=-1)
            no_clash = bool(np.all(all_d >= 0.50))
            is_ok = bonds_ok and no_clash
            valid[i] = is_ok

            set_mol_coords(mol, ri)
            ff = AllChem.MMFFGetMoleculeForceField(
                mol, props, nonBondedThresh=100.0, ignoreInterfragInteractions=False
            )
            e_val = float(ff.CalcEnergy())
            g_val = np.asarray(ff.CalcGrad(), dtype=np.float64).reshape(A, 3)
            e_mmff[i] = e_val
            delta_E[i] = e_val - float(E_star[i])
            f_rms[i] = float(np.sqrt(np.mean(g_val ** 2)))
            kab_rmsd[i] = kabsch_rmsd_single(ri, R_star[i])
            heavy_kab_rmsd[i] = kabsch_rmsd_single(ri[heavy_mask], R_star[i][heavy_mask])
            if R_prev is not None and np.all(np.isfinite(R_prev[i])):
                step_resid[i] = float(np.sqrt(np.mean(np.sum((ri - R_prev[i]) ** 2, axis=-1))))

        n_valid = int(valid.sum())
        fin = np.isfinite(delta_E)
        n_fin = int(fin.sum())

        if n_valid > 0:
            em_v = e_mmff[valid]
            de_v = delta_E[valid]
            ade_v = np.abs(de_v)
            fr_v = f_rms[valid]
            kr_v = kab_rmsd[valid]
            hkr_v = heavy_kab_rmsd[valid]
            # Strict two-sided + force-norm convergence gates (closes one-sided negative delta_E loophole!)
            conv_1_mask = valid & (np.abs(delta_E) < 1.0) & (f_rms < 5.0)
            conv_05_mask = valid & (np.abs(delta_E) < 0.5) & (f_rms < 5.0)
            basin_mask = valid & (heavy_kab_rmsd < 0.25)
            conv_and_basin_mask = conv_1_mask & basin_mask
            per_T[f"T{T}"] = {
                "n_total": N,
                "n_valid": n_valid,
                "bond_valid_pct": round(100.0 * n_valid / N, 2),
                "E_mmff_mean_valid": round(float(np.mean(em_v)), 4),
                "delta_E_mean_valid": round(float(np.mean(de_v)), 4),
                "delta_E_median_valid": round(float(np.median(de_v)), 4),
                "abs_delta_E_mean_valid": round(float(np.mean(ade_v)), 4),
                "abs_delta_E_median_valid": round(float(np.median(ade_v)), 4),
                "delta_E_median_all": round(float(np.median(delta_E[fin])), 4) if n_fin > 0 else None,
                "f_mmff_rms_mean_valid": round(float(np.mean(fr_v)), 4),
                "kabsch_rmsd_mean_valid": round(float(np.mean(kr_v)), 5),
                "heavy_kabsch_rmsd_mean_valid": round(float(np.mean(hkr_v)), 5),
                "conv_pct_lt_1kcal": round(100.0 * float(conv_1_mask.sum()) / N, 2),
                "conv_pct_lt_0.5kcal": round(100.0 * float(conv_05_mask.sum()) / N, 2),
                "basin_fid_pct_lt_0.25A": round(100.0 * float(basin_mask.sum()) / N, 2),
                "conv_and_basin_pct": round(100.0 * float(conv_and_basin_mask.sum()) / N, 2),
                "step_resid_A_valid": round(float(np.nanmean(step_resid[valid])), 6) if R_prev is not None else None,
                "norm_ratio_T_over_16": round(norm_ratio, 5) if norm_ratio is not None else None,
                "ms_per_conformer": round(ms_b100, 4) if ms_b100 is not None else None,
                "ms_per_conformer_B100_throughput": round(ms_b100, 4) if ms_b100 is not None else None,
                "ms_per_conformer_B1_latency": round(ms_b1, 4) if ms_b1 is not None else None,
            }
        else:
            per_T[f"T{T}"] = {
                "n_total": N,
                "n_valid": 0,
                "bond_valid_pct": 0.0,
                "E_mmff_mean_valid": None,
                "delta_E_mean_valid": None,
                "delta_E_median_valid": None,
                "abs_delta_E_mean_valid": None,
                "abs_delta_E_median_valid": None,
                "delta_E_median_all": round(float(np.median(delta_E[fin])), 4) if n_fin > 0 else None,
                "f_mmff_rms_mean_valid": None,
                "kabsch_rmsd_mean_valid": None,
                "heavy_kabsch_rmsd_mean_valid": None,
                "conv_pct_lt_1kcal": 0.0,
                "conv_pct_lt_0.5kcal": 0.0,
                "basin_fid_pct_lt_0.25A": 0.0,
                "conv_and_basin_pct": 0.0,
                "step_resid_A_valid": None,
                "norm_ratio_T_over_16": round(norm_ratio, 5) if norm_ratio is not None else None,
                "ms_per_conformer": round(ms_b100, 4) if ms_b100 is not None else None,
                "ms_per_conformer_B100_throughput": round(ms_b100, 4) if ms_b100 is not None else None,
                "ms_per_conformer_B1_latency": round(ms_b1, 4) if ms_b1 is not None else None,
            }

    # Include saved classical baselines from prep summary if available
    classical_split: Dict[str, Any] = {}
    prep_sum_path = data_dir / f"{molecule}_prep_summary.json"
    if prep_sum_path.exists():
        ps = json.loads(prep_sum_path.read_text())
        classical_split = ps.get("classical_baselines", {}).get(split, {})

    return {
        "molecule": molecule,
        "split": split,
        "ignore_interfrag_interactions": False,
        "init_delta_E_mean": round(float(np.mean(E0_mmff - E_star)), 4),
        "init_f_mmff_rms_mean": round(float(ref_npz[f"{split}_F0_mmff_rms"].mean()), 4),
        "rdkit_mmff94s_baseline": {
            "delta_E_mean": 0.0,
            "f_mmff_rms_mean": round(float(np.mean(F_star_rms)), 5),
            "converged_pct": round(mmff_conv_pct, 2),
            "ms_per_conformer": round(mmff_ms, 4),
        },
        "memorizer_1template_baseline": memorizer_stats,
        "classical_baselines": classical_split,
        "first_step": first_step_stats,
        "horizons": per_T,
    }


def verify_at_at_interfrag_active(data_dir: Path = DATA_DIR) -> Dict[str, Any]:
    """Verify shifting AT-AT BP1 by +20 A changes E_MMFF by > 10 kcal/mol (proving interfrag physics active)."""
    mol_path = data_dir / "at_at_template.mol"
    npz_path = data_dir / "at_at_mmff.npz"
    mol = Chem.MolFromMolBlock(mol_path.read_text(), removeHs=False)
    assert mol is not None
    ref = np.load(npz_path)
    R_star0 = ref["test_dft_R_star"][0].astype(np.float64)
    R0 = ref["test_dft_R0"][0].astype(np.float64)
    frags = [list(f) for f in Chem.GetMolFrags(mol)]
    assert len(frags) == 4, f"Expected 4 fragments on AT-AT, got {len(frags)}"

    # Identify WC base-pair 1 (closest inter-fragment pair to frag 0 forms BP0; remaining 2 frags form BP1)
    coms = [R_star0[f].mean(axis=0) for f in frags]
    partner0 = min((j for j in range(1, 4)), key=lambda j: float(np.linalg.norm(coms[0] - coms[j])))
    bp0_frags = {0, partner0}
    bp1_frags = [j for j in range(4) if j not in bp0_frags]
    bp1_atoms = [a for j in bp1_frags for a in frags[j]]

    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
    set_mol_coords(mol, R_star0)
    ff = AllChem.MMFFGetMoleculeForceField(
        mol, props, nonBondedThresh=100.0, ignoreInterfragInteractions=False
    )

    def _eval_shifts(R_geom: np.ndarray) -> Dict[str, float]:
        E_base = float(ff.CalcEnergy(R_geom.reshape(-1).tolist()))
        R_bp1 = R_geom.copy()
        R_bp1[bp1_atoms] += np.array([20.0, 0.0, 0.0], dtype=np.float64)
        E_bp1 = float(ff.CalcEnergy(R_bp1.reshape(-1).tolist()))

        R_f0 = R_geom.copy()
        R_f0[frags[0]] += np.array([20.0, 0.0, 0.0], dtype=np.float64)
        E_f0 = float(ff.CalcEnergy(R_f0.reshape(-1).tolist()))

        R_sep4 = R_geom.copy()
        for fi, fatoms in enumerate(frags):
            R_sep4[fatoms] += np.array([20.0 * fi, 0.0, 0.0], dtype=np.float64)
        E_sep4 = float(ff.CalcEnergy(R_sep4.reshape(-1).tolist()))
        return {
            "E_orig_kcal": round(E_base, 4),
            "abs_dE_bp1_20A_kcal": round(abs(E_bp1 - E_base), 4),
            "abs_dE_frag0_20A_kcal": round(abs(E_f0 - E_base), 4),
            "abs_dE_4monomers_kcal": round(abs(E_sep4 - E_base), 4),
        }

    s_star = _eval_shifts(R_star0)
    s_r0 = _eval_shifts(R0)
    passed = bool(
        (s_star["abs_dE_bp1_20A_kcal"] > 10.0)
        and (s_star["abs_dE_frag0_20A_kcal"] > 10.0)
        and (s_star["abs_dE_4monomers_kcal"] > 25.0)
        and (s_r0["abs_dE_frag0_20A_kcal"] > 10.0)
        and (s_r0["abs_dE_4monomers_kcal"] > 20.0)
    )
    return {
        "n_frags": len(frags),
        "bp1_atoms_shifted": len(bp1_atoms),
        "at_equilibrium_R_star0": s_star,
        "at_thermal_R0_0": s_r0,
        "pass": passed,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Candidate 3 RDKit MMFF94s prep & exact external evaluator")
    p.add_argument("--prep", action="store_true", help="Generate data_cand3/<mol>_mmff.npz datasets")
    p.add_argument("--molecules", nargs="+", default=list(DATASET_SPECS.keys()))
    p.add_argument("--eval-npz", type=str, default=None)
    p.add_argument("--molecule", type=str, default="aspirin")
    p.add_argument("--split", choices=["val", "test_dft", "test_noisy"], default="test_dft")
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--check-interfrag", action="store_true", help="Verify AT-AT interfragment MMFF94s energy > 10 kcal/mol")
    args = p.parse_args()

    if args.check_interfrag:
        res = verify_at_at_interfrag_active()
        print(json.dumps(res, indent=2))
        if not res["pass"]:
            raise SystemExit(1)
        return

    if args.prep:
        summaries = {}
        for m in args.molecules:
            summaries[m] = prep_molecule(m)
        (DATA_DIR / "prep_all_summary.json").write_text(json.dumps(summaries, indent=2))
        return

    if args.eval_npz is not None:
        res = eval_mmff_batch(args.molecule, Path(args.eval_npz), split=args.split)
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(res, indent=2))
        else:
            print(json.dumps(res, indent=2))
        return

    p.print_help()


if __name__ == "__main__":
    main()
