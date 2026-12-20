#!/usr/bin/env python3
"""test_exp18_unit.py: Comprehensive physics, symmetry, fairness, RDKit, and GPU smoke
unit-test suite for all 3 Paper v2 candidates in exp18_physics_candidates/.

Saves complete JSON report to ./unit_test_exp18.json.
"""

from __future__ import annotations

import json
import math
import py_compile
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import common_models as cm
import cand1_scf_potential as c1
import cand2_mori_zwanzig as c2
import cand3_conformer_opt as c3


def random_so3_matrix(seed: int = 777) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    assert abs(np.linalg.det(Q) - 1.0) < 1e-12
    assert np.max(np.abs(Q.T @ Q - np.eye(3))) < 1e-12
    return Q


def check_nonzero_norm_grads(model: nn.Module, arch: str) -> Dict[str, Any]:
    """Verify every norm/final_norm parameter receives strictly nonzero finite gradient."""
    checked: Dict[str, float] = {}
    all_ok = True
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(tok in name for tok in ("final_norm", "norm1", "norm2", "q_norm", "k_norm")):
            g = p.grad
            gn = float(g.detach().float().norm().item()) if (g is not None and torch.all(torch.isfinite(g))) else 0.0
            checked[name] = gn
            if gn <= 0.0:
                all_ok = False
    has_final_norm = any("final_norm" in k for k in checked)
    return {
        "has_final_norm_params": has_final_norm,
        "all_norm_grads_nonzero": bool(all_ok and (len(checked) > 0)),
        "min_norm_grad": min(checked.values()) if checked else None,
        "n_norm_params_checked": len(checked),
    }


def finite_diff_force_check(
    energy_fn,
    energy_and_forces_fn,
    R_np: np.ndarray,
    device: torch.device,
    eps: float = 1e-5,
    n_coords: int = 12,
) -> Dict[str, Any]:
    """Check F == -grad_R E(R) via central finite differences in FP64."""
    R0 = torch.tensor(R_np[None, :, :], dtype=torch.float64, device=device, requires_grad=True)
    E0, F0 = energy_and_forces_fn(R0)
    F_auto = F0[0].detach().cpu().numpy()

    A = R_np.shape[0]
    rng = np.random.default_rng(101)
    pairs = [(int(rng.integers(0, A)), int(rng.integers(0, 3))) for _ in range(n_coords)]
    fd_vals = []
    ag_vals = []
    for ai, ci in pairs:
        Rp = R_np.copy()
        Rm = R_np.copy()
        Rp[ai, ci] += eps
        Rm[ai, ci] -= eps
        with torch.no_grad():
            Ep = energy_fn(torch.tensor(Rp[None], dtype=torch.float64, device=device)).item()
            Em = energy_fn(torch.tensor(Rm[None], dtype=torch.float64, device=device)).item()
        f_fd = -(Ep - Em) / (2.0 * eps)
        fd_vals.append(f_fd)
        ag_vals.append(float(F_auto[ai, ci]))
    fd_arr = np.array(fd_vals)
    ag_arr = np.array(ag_vals)
    rel_err = float(np.linalg.norm(fd_arr - ag_arr) / max(1e-8, np.linalg.norm(fd_arr)))
    max_abs = float(np.max(np.abs(fd_arr - ag_arr)))
    return {
        "rel_err": rel_err,
        "max_abs_err": max_abs,
        "pass": bool(rel_err < 1e-4),
    }


def run_all_tests() -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report: Dict[str, Any] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "tests": {},
        "all_passed": True,
    }

    def _record(section: str, data: Dict[str, Any], passed: bool) -> None:
        data["PASS"] = bool(passed)
        report["tests"][section] = data
        if not passed:
            report["all_passed"] = False
        print(f"[UNIT] {section:34s} -> {'PASS' if passed else 'FAIL'}")

    # ==========================================================================
    # TEST 1: Static compilation of all suite scripts
    # ==========================================================================
    py_files = [
        "common_models.py",
        "cand1_scf_potential.py",
        "cand2_mori_zwanzig.py",
        "prep_cand3_mmff.py",
        "cand3_conformer_opt.py",
        "test_exp18_unit.py",
    ]
    comp_ok = True
    comp_res: Dict[str, str] = {}
    for fn in py_files:
        fp = BASE_DIR / fn
        try:
            py_compile.compile(str(fp), doraise=True)
            comp_res[fn] = "OK"
        except Exception as e:
            comp_res[fn] = f"FAIL: {e}"
            comp_ok = False
    _record("1_py_compile", {"files": comp_res}, comp_ok)

    # ==========================================================================
    # TEST 2: Cayley SU(2), Dirac Swap, & Elsasser Exact Norm/Invariant Math
    # ==========================================================================
    cm.seed_everything(42)
    h_q = torch.randn(4, 12, 16, 4, dtype=torch.float64, device=device)
    t_q = torch.randn(4, 12, 16, 3, dtype=torch.float64, device=device)
    h_q_rot = cm.quat_left_boris_double(h_q, t_q)
    cayley_norm_err = float((h_q_rot.norm(dim=-1) - h_q.norm(dim=-1)).abs().max().item())

    u_4 = torch.randn(4, 12, 8, 4, dtype=torch.float64, device=device)
    s_4 = torch.randn(4, 12, 4, 1, dtype=torch.float64, device=device)
    u_sw = cm.dirac_chirality_swap_u(u_4, s_4)
    dirac_norm_err = float((u_sw.pow(2).sum(dim=(-1, -2)) - u_4.pow(2).sum(dim=(-1, -2))).abs().max().item())

    # Unit-RMS encoding check
    mol_asp = cm.load_molecule_dataset("aspirin", heavy_only=False)
    enc = cm.MolGeometryEncoder(64, 4, mol_asp["r_cut"]).to(device)
    R_sample = torch.tensor(mol_asp["R_all"][mol_asp["train_idx"][:16]], dtype=torch.float32, device=device)
    z_asp = torch.tensor(mol_asp["z_idx"], dtype=torch.long, device=device)
    with torch.no_grad():
        x0_s, _, _, _, _, _, _ = enc(R_sample, z_asp)
    x0_std = float(x0_s.std().item())

    geom_ok = (cayley_norm_err < 1e-13) and (dirac_norm_err < 1e-13) and (0.6 <= x0_std <= 1.5)
    _record(
        "2_cayley_dirac_unit_rms",
        {
            "cayley_su2_norm_err_fp64": cayley_norm_err,
            "dirac_swap_norm_err_fp64": dirac_norm_err,
            "x0_unit_rms_std": round(x0_std, 4),
        },
        geom_ok,
    )

    # ==========================================================================
    # TEST 2B: Chronological Splits (>=2000 gap, >=5ps+200 test), FP64 Energy Centering, ModelEMA
    # ==========================================================================
    split_energy_res: Dict[str, Any] = {}
    se_ok = True
    for mname in ("uracil", "aspirin", "ac_ala3_nhme", "at_at"):
        m_d = cm.load_molecule_dataset(mname, heavy_only=False)
        tr_s, tr_e = m_d["train_block"]
        va_s, va_e = m_d["val_block"]
        te_s, te_e = m_d["test_block"]
        max_rollout_steps = int(round(5000.0 / m_d["dt_fs"]))
        test_len = te_e - te_s
        gap_tv = int(m_d["val_idx"].min() - m_d["train_idx"].max())
        gap_vt = int(m_d["test_idx"].min() - m_d["val_idx"].max())
        e_tr_mean = float(m_d["E_all"][m_d["train_idx"]].mean())
        e_f32_err = float(np.max(np.abs(m_d["E_all"].astype(np.float32).astype(np.float64) - m_d["E_all"])))
        e_offset = float(m_d["E_offset_kcal"])
        m_ok = (
            (gap_tv >= 2000)
            and (gap_vt >= 2000)
            and (test_len >= max_rollout_steps + 200)
            and (abs(e_tr_mean) < 1e-10)
            and (m_d["E_mean_train"] == 0.0)
            and (e_offset < -100000.0)
            and (e_f32_err < 1e-4)
        )
        se_ok = se_ok and m_ok
        split_energy_res[mname] = {
            "train_block": [tr_s, tr_e],
            "val_block": [va_s, va_e],
            "test_block": [te_s, te_e],
            "test_len": test_len,
            "max_rollout_steps_5ps": max_rollout_steps,
            "gap_train_val": gap_tv,
            "gap_val_test": gap_vt,
            "E_offset_kcal": round(e_offset, 3),
            "E_centered_train_mean": e_tr_mean,
            "E_fp32_max_quant_err_kcal": e_f32_err,
            "pass": m_ok,
        }

    # Verify ModelEMA tracks strictly requires_grad parameters (zero frozen layer0/pmf_base/rbf buffers!)
    law_ema_chk, _ = cm.fit_harmonic_cov_energy0(mol_asp, device=device, steps=20, lr=0.1, seed=42)
    m_ema_chk = c1.build_cand1_model("cayley_elsasser_scf", mol_asp, device=device, layer0=law_ema_chk, use_layer0=True)
    ema_chk = cm.ModelEMA(m_ema_chk, decay=0.995)
    req_grad_names = {n for n, p in m_ema_chk.named_parameters() if p.requires_grad}
    ema_keys = set(ema_chk.shadow.keys())
    ema_ok = (
        (ema_keys == req_grad_names)
        and (not any(k.startswith("layer0.") or ".rbf." in k for k in ema_keys))
    )
    se_ok = se_ok and ema_ok
    _record(
        "2b_splits_fp64_centering_ema",
        {
            "molecules": split_energy_res,
            "ema_trainable_only_exact": ema_ok,
            "ema_n_shadow_tensors": len(ema_keys),
        },
        se_ok,
    )

    # ==========================================================================
    # TEST 3: AT-AT HarmonicCovEnergy0 Exact Non-Bonded Isolation (0.0 leak!)
    # ==========================================================================
    mol_at = cm.load_molecule_dataset("at_at", heavy_only=False)
    law_at, law_at_stats = cm.fit_harmonic_cov_energy0(mol_at, device=device, steps=300, lr=0.1, seed=42)
    comps = mol_at["topo"]["components"]
    bps = mol_at["topo"]["base_pairs"]
    assert len(bps) == 2 and len(mol_at["topo"]["hbonds"]) == 4
    bp0_atoms = [a for ci in bps[0] for a in comps[ci]["atoms"]]
    bp1_atoms = [a for ci in bps[1] for a in comps[ci]["atoms"]]
    comp_of = {a: ci for ci, c in enumerate(comps) for a in c["atoms"]}
    inter_comp_edges = sum(
        1 for i, j in zip(law_at.edge_i.cpu().tolist(), law_at.edge_j.cpu().tolist()) if comp_of[i] != comp_of[j]
    )
    R_at0 = mol_at["R_all"][mol_at["test_idx"][0]].copy()
    R_at_shift = R_at0.copy()
    R_at_shift[bp1_atoms] += np.array([5.0, -3.0, 2.0], dtype=np.float64)

    E_orig, F_orig = law_at.energy_and_forces(torch.tensor(R_at0[None], dtype=torch.float64, device=device))
    E_shft, F_shft = law_at.energy_and_forces(torch.tensor(R_at_shift[None], dtype=torch.float64, device=device))
    e_leak = float((E_orig.detach() - E_shft.detach()).abs().item())
    f_leak_bp0 = float((F_orig.detach()[0, bp0_atoms] - F_shft.detach()[0, bp0_atoms]).abs().max().item())
    f_leak_all = float((F_orig.detach() - F_shft.detach()).abs().max().item())
    cls2_count = int((law_at.edge_cls > 1).sum().item())
    iso_ok = (inter_comp_edges == 0) and (cls2_count == 0) and (f_leak_bp0 == 0.0) and (e_leak < 1e-11) and (f_leak_all < 1e-11)
    _record(
        "3_at_at_cov_isolation",
        {
            "n_base_pairs": len(bps),
            "n_wc_hbonds": len(mol_at["topo"]["hbonds"]),
            "bp1_shifted_atoms": len(bp1_atoms),
            "inter_component_edges": inter_comp_edges,
            "cls2_nonbonded_edges": cls2_count,
            "energy_leak_kcal": e_leak,
            "force_leak_bp0_exact": f_leak_bp0,
            "force_leak_all_fp64_ulp": f_leak_all,
            "fit_train_force_mae": round(law_at_stats["train_force_mae"], 3),
        },
        iso_ok,
    )

    # ==========================================================================
    # TEST 4: Candidate 1 — Parity, Zero-LN, FD Force, Symmetries, 20-step Smoke & T=64
    # ==========================================================================
    law_asp, _ = cm.fit_harmonic_cov_energy0(mol_asp, device=device, steps=300, lr=0.1, seed=42)
    Q_np = random_so3_matrix(777)
    Q_t = torch.tensor(Q_np, dtype=torch.float64, device=device)
    shift_t = torch.tensor([3.14, -2.71, 1.41], dtype=torch.float64, device=device).view(1, 1, 3)
    R_test_one = mol_asp["R_all"][mol_asp["test_idx"][0]]
    R_fp64 = torch.tensor(R_test_one[None], dtype=torch.float64, device=device)
    R_rot = torch.matmul(R_fp64, Q_t.T)
    R_tr = R_fp64 + shift_t

    cand1_res: Dict[str, Any] = {}
    cand1_neural_params: List[int] = []
    cand1_ok = True

    for arch in c1.CAND1_MODELS:
        cm.seed_everything(42)
        m = c1.build_cand1_model(arch, mol_asp, device=device, layer0=law_asp, use_layer0=True)
        pc = cm.count_params(m)
        zln_ok, norms = cm.audit_zero_ln(m)
        expect_zln = arch in c1.CAND1_ZEROLN_MODELS
        zln_pass = (zln_ok == expect_zln) and (True if expect_zln else any("RMSNorm" in s for s in norms))
        if arch != "layer0_cov_only":
            cand1_neural_params.append(pc["neural"])

        # Cast copy to FP64 for exact FD & symmetry proofs
        m64 = c1.build_cand1_model(arch, mol_asp, device=device, layer0=law_asp, use_layer0=True).to(torch.float64)
        m64.load_state_dict(m.state_dict())
        m64.eval()
        T_chk = 4 if m64.is_looped else 1

        fd = finite_diff_force_check(
            lambda R_in: m64.energy(R_in, z_asp, n_loops=T_chk),
            lambda R_in: m64.energy_and_forces(R_in, z_asp, n_loops=T_chk)[:2],
            R_test_one,
            device=device,
        )
        E0, F0, _ = m64.energy_and_forces(R_fp64.detach().requires_grad_(True), z_asp, n_loops=T_chk)
        E_rot, F_rot, _ = m64.energy_and_forces(R_rot.detach().requires_grad_(True), z_asp, n_loops=T_chk)
        E_tr, F_tr, _ = m64.energy_and_forces(R_tr.detach().requires_grad_(True), z_asp, n_loops=T_chk)

        F0_rot = torch.matmul(F0, Q_t.T)
        so3_err = float((F_rot - F0_rot).abs().max().item() / max(1.0, float(F0.abs().max().item())))
        trans_err = float((F_tr - F0).abs().max().item() / max(1.0, float(F0.abs().max().item())))
        lin_mom = float(F0.sum(dim=1).norm().item())
        ang_mom = float(torch.cross(R_fp64, F0, dim=-1).sum(dim=1).norm().item())

        sym_pass = (so3_err < 1e-5) and (trans_err < 1e-6) and (lin_mom < 1e-11) and (ang_mom < 1e-10)

        # 20-step training smoke test + final_norm gradient check + T=64 forward check
        grad_info: Dict[str, Any] = {}
        smoke_info: Dict[str, Any] = {}
        if arch != "layer0_cov_only":
            # Verify 1-step grad on final_norm before full 20-step smoke
            R_b = torch.tensor(mol_asp["R_all"][mol_asp["train_idx"][:8]], dtype=torch.float32, device=device, requires_grad=True)
            F_b = torch.tensor(mol_asp["F_all"][mol_asp["train_idx"][:8]], dtype=torch.float32, device=device)
            E_b = torch.tensor(mol_asp["E_all"][mol_asp["train_idx"][:8]], dtype=torch.float32, device=device)
            m.train()
            m.zero_grad(set_to_none=True)
            Ep, Fp, _ = m.energy_and_forces(R_b, z_asp, n_loops=8, create_graph=True)
            loss = 0.99 * F.mse_loss(Fp, F_b) + 0.01 * F.mse_loss(Ep, E_b)
            loss.backward()
            if arch in ("b1_rmsnorm_scf", "dyt_scf", "derf_scf"):
                grad_info = check_nonzero_norm_grads(m, arch)
                grad_pass = bool(grad_info["has_final_norm_params"] and grad_info["all_norm_grads_nonzero"])
            else:
                grad_pass = True

            m_tr, tr_info = c1.train_cand1_model(
                arch=arch, mol=mol_asp, device=device, seed=42, lr=1e-3, steps=20,
                batch_size=16, t_train=8, use_layer0=True, layer0=law_asp,
            )
            t64 = c1.eval_static_split(
                m_tr, mol_asp, mol_asp["test_idx"][:16], device,
                n_loops=64 if m_tr.is_looped else 1, dtype=torch.float32, compute_fp_resid=m_tr.is_looped,
            )
            smoke_pass = (
                (tr_info["nan_steps"] == 0)
                and (tr_info["n_skipped_nonfinite"] == 0)
                and math.isfinite(t64["force_mae"])
            )
            smoke_info = {
                "ms_per_train_step": tr_info["ms_per_train_step"],
                "nan_steps": tr_info["nan_steps"],
                "n_skipped_nonfinite": tr_info["n_skipped_nonfinite"],
                "t64_force_mae": t64["force_mae"],
                "t64_norm_ratio": t64["norm_ratio_T_over_8"],
            }
        else:
            grad_pass = True
            smoke_pass = True

        arch_pass = bool(zln_pass and fd["pass"] and sym_pass and grad_pass and smoke_pass)
        cand1_ok = cand1_ok and arch_pass
        cand1_res[arch] = {
            "params": pc,
            "zero_ln_pass": zln_pass,
            "found_norms": norms,
            "fd_check": fd,
            "so3_rel_err": so3_err,
            "trans_rel_err": trans_err,
            "lin_mom_fp64": lin_mom,
            "ang_mom_fp64": ang_mom,
            "norm_grad_check": grad_info,
            "smoke": smoke_info,
            "pass": arch_pass,
        }

    # Check parameter parity across Cand 1 neural models (within +/-5%)
    p_min, p_max = min(cand1_neural_params), max(cand1_neural_params)
    parity_spread_pct = 100.0 * (p_max - p_min) / float(np.mean(cand1_neural_params))
    parity_ok = parity_spread_pct <= 5.0
    cand1_ok = cand1_ok and parity_ok

    # Benchmark 100-step FP64 vs FP32 symplectic Velocity Verlet timing & shadow energy drift on cayley_elsasser_scf
    m_bench = c1.build_cand1_model("cayley_elsasser_scf", mol_asp, device=device, layer0=law_asp, use_layer0=True)
    win_b = cm.sample_rollout_windows(mol_asp, split="test", horizon_steps=100, n_rollouts=30)
    bench_verlet: Dict[str, Any] = {}
    for dt_name, f_dt in [("fp64", torch.float64), ("fp32", torch.float32)]:
        rm = c1.build_cand1_model("cayley_elsasser_scf", mol_asp, device=device, layer0=law_asp, use_layer0=True).to(f_dt)
        rm.load_state_dict(m_bench.state_dict())
        rm.eval()
        if device.type == "cuda":
            torch.cuda.synchronize()
        tb0 = time.perf_counter()

        def _ff(R64, st):
            Ri = R64.to(f_dt).detach().requires_grad_(True)
            Ep, Fp, _ = rm.energy_and_forces(Ri, z_asp, n_loops=8, create_graph=False)
            F64 = Fp.detach().to(torch.float64)
            if f_dt != torch.float64:
                F64 = F64 - F64.mean(dim=1, keepdim=True)
            return F64, Ep.detach().to(torch.float64), None

        roll = cm.verlet_nve_rollout(_ff, win_b["R"][:, 0], win_b["V"][:, 0], mol_asp["masses"], mol_asp["dt_fs"], 100, device, batch_size=30)
        if device.type == "cuda":
            torch.cuda.synchronize()
        sec = time.perf_counter() - tb0
        ev = cm.evaluate_md_rollout(roll, win_b["R"], win_b["V"], mol_asp)
        bench_verlet[dt_name] = {
            "ms_per_step_30roll": round(1000.0 * sec / 100.0, 3),
            "est_5ps_10k_steps_sec": round(sec * 100.0, 1),
            "dE_rel": ev["dE_rel"],
            "com_pos_drift_A": ev["com_pos_drift_A"],
        }
    verlet_ok = (bench_verlet["fp64"]["com_pos_drift_A"] is not None) and (bench_verlet["fp64"]["com_pos_drift_A"] < 1e-8)
    cand1_ok = cand1_ok and verlet_ok

    _record(
        "4_cand1_scf_potential",
        {
            "parity_spread_pct": round(parity_spread_pct, 2),
            "neural_param_range": [p_min, p_max],
            "models": cand1_res,
            "verlet_benchmark_aspirin_T8": bench_verlet,
        },
        cand1_ok,
    )

    # ==========================================================================
    # TEST 5: Candidate 2 — Unified Frame Parity, Markov Control, Exact BPTT, Zero-LN, Symmetries
    # ==========================================================================
    mol_ala_h = cm.load_molecule_dataset("ac_ala3_nhme", heavy_only=True)
    mol_at_h = cm.load_molecule_dataset("at_at", heavy_only=True)
    assert mol_ala_h["A"] == 20 and mol_at_h["A"] == 38 and len(mol_at_h["topo"]["hbonds"]) == 4

    unified_ala = c2.build_cand2_unified_train_data(mol_ala_h, horizon_steps=16, n_train_windows=c2.CAND2_DEFAULT_TRAIN_WINDOWS)
    unified_at = c2.build_cand2_unified_train_data(mol_at_h, horizon_steps=16, n_train_windows=c2.CAND2_DEFAULT_TRAIN_WINDOWS)
    # Verify exact 100% unique-frame parity between Stage 1 unique_train_idx and Stage 2 win_tr!
    ala_win_frames = np.unique(unified_ala["win_tr"]["starts"][:, None] + np.arange(17, dtype=np.int64)[None, :])
    at_win_frames = np.unique(unified_at["win_tr"]["starts"][:, None] + np.arange(17, dtype=np.int64)[None, :])
    frame_parity_ok = (
        np.array_equal(unified_ala["unique_train_idx"], ala_win_frames)
        and np.array_equal(unified_at["unique_train_idx"], at_win_frames)
        and (unified_ala["n_unique_train_frames"] == c2.CAND2_DEFAULT_TRAIN_WINDOWS * 17)
        and (unified_at["n_unique_train_frames"] == c2.CAND2_DEFAULT_TRAIN_WINDOWS * 17)
    )

    law_ala_h, _ = cm.fit_harmonic_cov_energy0(
        mol_ala_h, device=device, steps=300, lr=0.1, seed=42, train_idx=unified_ala["unique_train_idx"]
    )
    pmf_base, base_info = c2.train_stateless_pmf(
        kind="egnn", size="base24k", mol=mol_ala_h, device=device, layer0=law_ala_h,
        seed=42, lr=1e-3, steps=20, train_idx=unified_ala["unique_train_idx"],
    )

    z_ala = torch.tensor(mol_ala_h["z_idx"], dtype=torch.long, device=device)
    R_ala_one = mol_ala_h["R_all"][mol_ala_h["test_idx"][0]]
    R_a64 = torch.tensor(R_ala_one[None], dtype=torch.float64, device=device)
    R_a_rot = torch.matmul(R_a64, Q_t.T)
    R_a_tr = R_a64 + shift_t

    cand2_res: Dict[str, Any] = {}
    cand2_total_params: List[int] = []
    cand2_ok = frame_parity_ok

    for arch in c2.CAND2_MODELS:
        cm.seed_everything(42)
        if arch in c2.CAND2_STATELESS_MODELS:
            kind = "egnn" if arch == "pmf_egnn_stateless" else "schnet"
            m_1a, tr_1a = c2.train_stateless_pmf(
                kind=kind, size="full48k", mol=mol_ala_h, device=device, layer0=law_ala_h,
                seed=42, lr=1e-3, steps=15, train_idx=unified_ala["unique_train_idx"],
            )
            m, tr_1b = c2.train_stateless_pmf_rollout(
                pmf=m_1a, mol=mol_ala_h, unified=unified_ala, device=device,
                seed=42, lr=3e-4, steps=10, batch_size=8,
            )
            p_tot_neural = tr_1a["params"]["neural"]
            cand2_total_params.append(p_tot_neural)
            zln_ok, norms = cm.audit_zero_ln(m)
            zln_pass = zln_ok is True

            m64 = c2.HeavyStatelessPMF(kind=kind, r_cut=mol_ala_h["r_cut"], layer0=law_ala_h, size="full48k").to(device, torch.float64)
            m64.load_state_dict(m.state_dict())
            m64.eval()
            fd = finite_diff_force_check(
                lambda Rin: m64.energy(Rin, z_ala),
                lambda Rin: m64.energy_and_forces(Rin, z_ala),
                R_ala_one,
                device,
            )
            _, F0 = m64.energy_and_forces(R_a64.detach().requires_grad_(True), z_ala)
            _, F_rot = m64.energy_and_forces(R_a_rot.detach().requires_grad_(True), z_ala)
            _, F_tr = m64.energy_and_forces(R_a_tr.detach().requires_grad_(True), z_ala)
            so3_err = float((F_rot - torch.matmul(F0, Q_t.T)).abs().max().item() / max(1.0, float(F0.abs().max().item())))
            trans_err = float((F_tr - F0).abs().max().item() / max(1.0, float(F0.abs().max().item())))
            lin_mom = float(F0.sum(dim=1).norm().item())
            ang_mom = float(torch.cross(R_a64, F0, dim=-1).sum(dim=1).norm().item())
            sym_pass = (so3_err < 1e-5) and (trans_err < 1e-6) and (lin_mom < 1e-11) and (ang_mom < 1e-10)
            smoke_pass = (
                (tr_1a["n_skipped_nonfinite"] == 0)
                and (tr_1b["n_skipped_nonfinite"] == 0)
                and math.isfinite(tr_1b["val_best_win16_pos_rmse_A"])
                and (tr_1a["n_unique_train_frames"] == unified_ala["n_unique_train_frames"])
                and (tr_1b["n_unique_train_frames"] == unified_ala["n_unique_train_frames"])
            )
            arch_pass = bool(zln_pass and fd["pass"] and sym_pass and smoke_pass)
            cand2_res[arch] = {
                "params_total_neural": p_tot_neural,
                "zero_ln_pass": zln_pass,
                "fd_check": fd,
                "so3_rel_err": so3_err,
                "trans_rel_err": trans_err,
                "lin_mom_fp64": lin_mom,
                "ang_mom_fp64": ang_mom,
                "n_unique_train_frames": tr_1a["n_unique_train_frames"],
                "stage1b_val_win16_pos_rmse_A": tr_1b["val_best_win16_pos_rmse_A"],
                "stage1b_ms_per_step": tr_1b["ms_per_train_step"],
                "n_skipped_nonfinite": tr_1a["n_skipped_nonfinite"] + tr_1b["n_skipped_nonfinite"],
                "pass": arch_pass,
            }
        else:
            m = c2.MoriZwanzigMemoryForce(arch=arch, r_cut=mol_ala_h["r_cut"], pmf_base=pmf_base).to(device)
            zln_ok, norms = cm.audit_zero_ln(m)
            expect_zln = arch in c2.CAND2_ZEROLN_MODELS
            zln_pass = (zln_ok == expect_zln) and (True if expect_zln else any("RMSNorm" in s for s in norms))
            p_tot_neural = cm.count_params(m, exclude_prefixes=("pmf_base.layer0",))["neural"]
            cand2_total_params.append(p_tot_neural)

            # Verify ModelEMA excludes frozen pmf_base completely
            ema_mz = cm.ModelEMA(m, decay=0.995)
            ema_mz_ok = not any(k.startswith("pmf_base.") or ".rbf." in k for k in ema_mz.shadow.keys())

            # Verify final_norm grads on B1/DyT/Derf
            m.train()
            m.zero_grad(set_to_none=True)
            R_b = torch.tensor(mol_ala_h["R_all"][unified_ala["unique_train_idx"][:4]], dtype=torch.float32, device=device)
            st = m.init_state(R_b, z_ala)
            Fm, st = m.memory_force_step(R_b, z_ala, st)
            (Fm ** 2).mean().backward()
            grad_info = check_nonzero_norm_grads(m, arch) if arch in ("mz_b1_rmsnorm", "mz_dyt", "mz_derf") else {}
            grad_pass = (
                bool(grad_info["has_final_norm_params"] and grad_info["all_norm_grads_nonzero"])
                if grad_info
                else True
            )

            # FP64 exact symmetry & momentum conservation of F_mem after 3 recurrent steps
            m64 = c2.MoriZwanzigMemoryForce(arch=arch, r_cut=mol_ala_h["r_cut"], pmf_base=pmf_base).to(device, torch.float64)
            m64.load_state_dict(m.state_dict())
            m64.eval()
            with torch.no_grad():
                s0 = m64.init_state(R_a64, z_ala)
                sr = m64.init_state(R_a_rot, z_ala)
                st_tr = m64.init_state(R_a_tr, z_ala)
                for _ in range(3):
                    F0, s0 = m64.memory_force_step(R_a64, z_ala, s0)
                    F_rot, sr = m64.memory_force_step(R_a_rot, z_ala, sr)
                    F_tr, st_tr = m64.memory_force_step(R_a_tr, z_ala, st_tr)
            so3_err = float((F_rot - torch.matmul(F0, Q_t.T)).abs().max().item() / max(1e-6, float(F0.abs().max().item())))
            trans_err = float((F_tr - F0).abs().max().item() / max(1e-6, float(F0.abs().max().item())))
            lin_mom = float(F0.sum(dim=1).norm().item())
            ang_mom = float(torch.cross(R_a64, F0, dim=-1).sum(dim=1).norm().item())
            sym_pass = (so3_err < 1e-5) and (trans_err < 1e-6) and (lin_mom < 1e-12) and (ang_mom < 1e-11)

            # 10-step exact-BPTT training smoke test on unified windows
            m_tr, tr_info = c2.train_mz_memory_model(
                arch=arch, mol=mol_ala_h, pmf_base=pmf_base, device=device,
                seed=42, lr=1e-3, steps=10, batch_size=8, unified=unified_ala, detach_pmf_from_R=False,
            )
            smoke_pass = (
                (tr_info["nan_steps"] == 0)
                and (tr_info["n_skipped_nonfinite"] == 0)
                and (tr_info["detach_pmf_from_R"] is False)
                and (tr_info["n_unique_train_frames"] == unified_ala["n_unique_train_frames"])
                and math.isfinite(tr_info["val_best_win16_pos_rmse_A"])
            )
            arch_pass = bool(zln_pass and ema_mz_ok and grad_pass and sym_pass and smoke_pass)
            cand2_res[arch] = {
                "params_memory_only": tr_info["params_memory_only"],
                "params_total_neural": p_tot_neural,
                "zero_ln_pass": zln_pass,
                "ema_excludes_frozen_pmf": ema_mz_ok,
                "found_norms": norms,
                "so3_rel_err": so3_err,
                "trans_rel_err": trans_err,
                "lin_mom_fp64": lin_mom,
                "ang_mom_fp64": ang_mom,
                "norm_grad_check": grad_info,
                "n_unique_train_frames": tr_info["n_unique_train_frames"],
                "ms_per_train_step": tr_info["ms_per_train_step"],
                "nan_steps": tr_info["nan_steps"],
                "n_skipped_nonfinite": tr_info["n_skipped_nonfinite"],
                "pass": arch_pass,
            }
        cand2_ok = cand2_ok and cand2_res[arch]["pass"]

    # Markov isolation verification: mz_markov_stateless has ZERO history dependence, mz_cayley_elsasser HAS history dependence
    R_hist_a = torch.tensor(mol_ala_h["R_all"][mol_ala_h["test_idx"][0:1]], dtype=torch.float64, device=device)
    R_hist_b = torch.tensor(mol_ala_h["R_all"][mol_ala_h["test_idx"][50:51]], dtype=torch.float64, device=device)
    R_query = torch.tensor(mol_ala_h["R_all"][mol_ala_h["test_idx"][100:101]], dtype=torch.float64, device=device)
    markov_diffs: Dict[str, float] = {}
    for mk_arch in ("mz_markov_stateless", "mz_cayley_elsasser"):
        cm.seed_everything(42)
        mm64 = c2.MoriZwanzigMemoryForce(arch=mk_arch, r_cut=mol_ala_h["r_cut"], pmf_base=pmf_base).to(device, torch.float64)
        mm64.eval()
        with torch.no_grad():
            sa = mm64.init_state(R_hist_a, z_ala)
            _, sa = mm64.memory_force_step(R_hist_a, z_ala, sa)
            Fa_q, _ = mm64.memory_force_step(R_query, z_ala, sa)

            sb = mm64.init_state(R_hist_b, z_ala)
            _, sb = mm64.memory_force_step(R_hist_b, z_ala, sb)
            Fb_q, _ = mm64.memory_force_step(R_query, z_ala, sb)
        markov_diffs[mk_arch] = float((Fa_q - Fb_q).abs().max().item())
    markov_isolation_ok = (markov_diffs["mz_markov_stateless"] < 1e-13) and (markov_diffs["mz_cayley_elsasser"] > 1e-4)

    # Exact BPTT finite-difference gradient proof (P1-1): detach_pmf_from_R=False vs exact FD in FP64
    bptt_check: Dict[str, Any] = {}
    bptt_ok = True
    win_bptt = unified_ala["win_tr"]
    Rb64 = torch.tensor(win_bptt["R"][:2, :5], dtype=torch.float64, device=device)
    Vb64 = torch.tensor(win_bptt["V"][:2, :5], dtype=torch.float64, device=device)
    Fb64 = torch.tensor(win_bptt["F"][:2, :5], dtype=torch.float64, device=device)
    Fb64 = Fb64 - Fb64.mean(dim=2, keepdim=True)
    m64_t = torch.tensor(mol_ala_h["masses"], dtype=torch.float64, device=device).view(1, mol_ala_h["A"], 1)
    inv_m64 = cm.KCAL_CONV / m64_t
    dt64 = mol_ala_h["dt_fs"]

    def _rollout_loss_fp64(mdl: c2.MoriZwanzigMemoryForce, detach_pmf: bool) -> torch.Tensor:
        R = Rb64[:, 0]
        V = Vb64[:, 0]
        st = mdl.init_state(R, z_ala)
        F_tot, _, _, st = mdl.total_force_step(R, z_ala, st, detach_pmf_from_R=detach_pmf)
        a = F_tot * inv_m64
        lp = torch.tensor(0.0, dtype=torch.float64, device=device)
        lv = torch.tensor(0.0, dtype=torch.float64, device=device)
        lf = F.mse_loss(F_tot, Fb64[:, 0])
        for t in range(4):
            Vh = V + 0.5 * dt64 * a
            R = R + dt64 * Vh
            F_tot, _, _, st = mdl.total_force_step(R, z_ala, st, detach_pmf_from_R=detach_pmf)
            a = F_tot * inv_m64
            V = Vh + 0.5 * dt64 * a
            Rc = R - (R * m64_t).sum(dim=1, keepdim=True) / m64_t.sum()
            Rtc = Rb64[:, t + 1] - (Rb64[:, t + 1] * m64_t).sum(dim=1, keepdim=True) / m64_t.sum()
            lp = lp + F.mse_loss(Rc, Rtc)
            lv = lv + F.mse_loss(V, Vb64[:, t + 1])
            lf = lf + F.mse_loss(F_tot, Fb64[:, t + 1])
        return 1000.0 * (lp / 4.0) + 50000.0 * (lv / 4.0) + 0.01 * (lf / 5.0)

    for bptt_arch in ("mz_cayley_elsasser", "mz_b1_rmsnorm"):
        cm.seed_everything(77)
        mb = c2.MoriZwanzigMemoryForce(arch=bptt_arch, r_cut=mol_ala_h["r_cut"], pmf_base=pmf_base).to(device, torch.float64)
        mb.eval()
        mb.zero_grad(set_to_none=True)
        loss_exact = _rollout_loss_fp64(mb, detach_pmf=False)
        loss_exact.backward()
        # Pick 10 trainable scalar parameter entries across pair_force_head & mem_block
        cand_params = [
            (n, p) for n, p in mb.named_parameters()
            if p.requires_grad and p.grad is not None and p.numel() >= 16 and ("pair_force_head" in n or "mem_block" in n)
        ]
        rng_fd = np.random.default_rng(123)
        ag_exact_v: List[float] = []
        fd_v: List[float] = []
        eps_fd = 1e-6
        chosen = []
        for idx_p in range(10):
            _, p_t = cand_params[idx_p % len(cand_params)]
            flat_i = int(rng_fd.integers(0, p_t.numel()))
            chosen.append((p_t, flat_i))
            ag_exact_v.append(float(p_t.grad.reshape(-1)[flat_i].item()))
        for p_t, flat_i in chosen:
            with torch.no_grad():
                orig = float(p_t.data.reshape(-1)[flat_i].item())
                p_t.data.reshape(-1)[flat_i] = orig + eps_fd
            lp_fd = float(_rollout_loss_fp64(mb, detach_pmf=True).item())
            with torch.no_grad():
                p_t.data.reshape(-1)[flat_i] = orig - eps_fd
            lm_fd = float(_rollout_loss_fp64(mb, detach_pmf=True).item())
            with torch.no_grad():
                p_t.data.reshape(-1)[flat_i] = orig
            fd_v.append((lp_fd - lm_fd) / (2.0 * eps_fd))
        ag_arr = np.array(ag_exact_v, dtype=np.float64)
        fd_arr = np.array(fd_v, dtype=np.float64)
        cos_bptt = float(np.dot(ag_arr, fd_arr) / (np.linalg.norm(ag_arr) * np.linalg.norm(fd_arr) + 1e-18))
        rel_bptt = float(np.linalg.norm(ag_arr - fd_arr) / max(1e-12, np.linalg.norm(fd_arr)))
        a_ok = (cos_bptt > 0.9999) and (rel_bptt < 1e-4)
        bptt_ok = bptt_ok and a_ok
        bptt_check[bptt_arch] = {"exact_bptt_fd_cos": round(cos_bptt, 8), "exact_bptt_fd_rel_err": rel_bptt, "pass": a_ok}

    p2_min, p2_max = min(cand2_total_params), max(cand2_total_params)
    p2_spread = 100.0 * (p2_max - p2_min) / float(np.mean(cand2_total_params))
    # Smoke-test Candidate 2 FP64 rollout + VACF + COM drift on mz_cayley_elsasser (0.1 ps = 100 steps)
    m_mz_bench = c2.MoriZwanzigMemoryForce(arch="mz_cayley_elsasser", r_cut=mol_ala_h["r_cut"], pmf_base=pmf_base).to(device)
    mz_roll_ev = c2.evaluate_cand2_rollout(
        m_mz_bench, "mz_cayley_elsasser", mol_ala_h, device=device, seed=42,
        n_rollouts=10, horizons_ps=(0.1,), force_dtype=torch.float64, save_traj_dir=None,
    )
    mz_roll_ok = (mz_roll_ev["0.1ps"]["com_pos_drift_A"] is not None) and (mz_roll_ev["0.1ps"]["com_pos_drift_A"] < 1e-8) and (mz_roll_ev["h_norm_ratio_end_over_16"] is not None)
    cand2_ok = cand2_ok and (p2_spread <= 5.0) and mz_roll_ok and markov_isolation_ok and bptt_ok
    _record(
        "5_cand2_mori_zwanzig",
        {
            "n_models": len(c2.CAND2_MODELS),
            "unified_frame_parity_exact": frame_parity_ok,
            "n_train_windows": unified_ala["n_train_windows"],
            "n_unique_train_frames": unified_ala["n_unique_train_frames"],
            "parity_spread_pct": round(p2_spread, 2),
            "total_neural_param_range": [p2_min, p2_max],
            "markov_history_diffs_fp64": markov_diffs,
            "markov_isolation_pass": markov_isolation_ok,
            "exact_bptt_fd_check": bptt_check,
            "at_at_heavy_A": mol_at_h["A"],
            "at_at_heavy_wc_pairs": len(mol_at_h["topo"]["hbonds"]),
            "models": cand2_res,
            "rollout_smoke_0.1ps_fp64": {
                "rollout_sec": mz_roll_ev["rollout_sec"],
                "est_5ps_5k_steps_sec": round(mz_roll_ev["rollout_sec"] * 50.0, 1),
                "h_norm_ratio_end_over_16": mz_roll_ev["h_norm_ratio_end_over_16"],
                "com_pos_drift_A": mz_roll_ev["0.1ps"]["com_pos_drift_A"],
                "vacf_cos": mz_roll_ev["0.1ps"]["vacf_cos"],
            },
        },
        cand2_ok,
    )

    # ==========================================================================
    # TEST 6: RDKit MMFF94s Interfrag Physics, Multi-Basin Diversity, Classical & Memorizer Baselines
    # ==========================================================================
    t_prep0 = time.perf_counter()
    prep_cmd = [str(c3.VENV_TOOLS_PY), str(c3.PREP_SCRIPT), "--prep"]
    proc = subprocess.run(prep_cmd, capture_output=True, text=True, check=False)
    prep_sec = time.perf_counter() - t_prep0
    prep_ok = (proc.returncode == 0)
    prep_summary = {}
    interfrag_res: Dict[str, Any] = {}
    basin_checks: Dict[str, Any] = {}
    if prep_ok:
        prep_summary = json.loads((c3.DATA_DIR / "prep_all_summary.json").read_text())
        for mname in ("uracil", "aspirin", "ac_ala3_nhme", "at_at"):
            ms = prep_summary.get(mname, {})
            div = ms.get("basin_diversity", {})
            tr_cl = div.get("train", {}).get("n_heavy_clusters_gt_0.25A", 0)
            te_cl = div.get("test_dft", {}).get("n_heavy_clusters_gt_0.25A", 0)
            te_rel = div.get("test_dft", {}).get("relax_R0_to_Rstar_heavy_rmsd_mean_A", 0.0)
            cl_dft = ms.get("classical_baselines", {}).get("test_dft", {})
            has_classical = (
                "rdkit_1thread_MMFFOptimizeMolecule" in cl_dft
                and "rdkit_multithread_MMFFOptimizeMoleculeConfs" in cl_dft
                and "scipy_lbfgsb_mmff94s" in cl_dft
                and "memorizer_1template_baseline" in ms
            )
            min_cl = 1 if mname == "uracil" else 2
            m_div_ok = (tr_cl >= min_cl) and (te_cl >= min_cl) and (te_rel > 0.5 if mname == "at_at" else True)
            basin_checks[mname] = {
                "train_clusters": tr_cl,
                "test_dft_clusters": te_cl,
                "test_dft_relax_heavy_A": te_rel,
                "has_classical_and_memorizer": has_classical,
                "pass": m_div_ok and has_classical,
            }
            if not (
                ms.get("atom_order_exact")
                and ms.get("bond_graph_exact")
                and ms.get("has_mmff")
                and (ms.get("ignore_interfrag_interactions") is False)
                and ms.get("gap_train_val", 0) >= 2000
                and ms.get("gap_val_test", 0) >= 2000
                and m_div_ok
                and has_classical
            ):
                prep_ok = False

        # Explicit P0-1 test: shift AT-AT BP1 by +20 A and assert |Delta E_MMFF| > 10 kcal/mol!
        if_proc = subprocess.run(
            [str(c3.VENV_TOOLS_PY), str(c3.PREP_SCRIPT), "--check-interfrag"],
            capture_output=True, text=True, check=False,
        )
        if if_proc.returncode == 0 and if_proc.stdout.strip():
            interfrag_res = json.loads(if_proc.stdout)
            if not interfrag_res.get("pass", False):
                prep_ok = False
        else:
            interfrag_res = {"returncode": if_proc.returncode, "stderr": if_proc.stderr[-300:], "pass": False}
            prep_ok = False

    _record(
        "6_rdkit_mmff94s_prep",
        {
            "returncode": proc.returncode,
            "prep_sec": round(prep_sec, 2),
            "stderr_tail": proc.stderr[-400:] if proc.stderr else "",
            "at_at_interfrag_shift20A_test": interfrag_res,
            "multi_basin_diversity_checks": basin_checks,
            "molecules_summary_compact": {
                m: {
                    "A": prep_summary[m]["A"],
                    "n_frags": prep_summary[m]["n_frags"],
                    "gap_train_val": prep_summary[m]["gap_train_val"],
                    "gap_val_test": prep_summary[m]["gap_val_test"],
                    "train_clusters": prep_summary[m]["basin_diversity"]["train"]["n_heavy_clusters_gt_0.25A"],
                    "test_dft_clusters": prep_summary[m]["basin_diversity"]["test_dft"]["n_heavy_clusters_gt_0.25A"],
                    "test_dft_relax_heavy_A": prep_summary[m]["basin_diversity"]["test_dft"]["relax_R0_to_Rstar_heavy_rmsd_mean_A"],
                    "memorizer_test_dft": prep_summary[m]["memorizer_1template_baseline"]["test_dft"],
                    "rdkit_1T_ms": prep_summary[m]["classical_baselines"]["test_dft"]["rdkit_1thread_MMFFOptimizeMolecule"]["full_2000"]["ms_per_conformer_B1_1thread"],
                    "rdkit_MT_ms": prep_summary[m]["classical_baselines"]["test_dft"]["rdkit_multithread_MMFFOptimizeMoleculeConfs"]["full_2000"]["ms_per_conformer_B100_multithread"],
                    "scipy_lbfgsb_ms": prep_summary[m]["classical_baselines"]["test_dft"]["scipy_lbfgsb_mmff94s"]["ms_per_conformer"],
                }
                for m in prep_summary
            } if prep_summary else {},
        },
        prep_ok,
    )

    # ==========================================================================
    # TEST 7: Candidate 3 — Hardened LoopedEGNNOpt, Step-wise Kabsch, B=1/B=100 Timing, Two-Sided Eval
    # ==========================================================================
    cand3_res: Dict[str, Any] = {}
    cand3_params: List[int] = []
    cand3_ok = prep_ok
    if prep_ok:
        data_asp = c3.load_cand3_npz("aspirin")
        z_c3 = torch.tensor(data_asp["z_idx"], dtype=torch.long, device=device)
        R0_one = torch.tensor(data_asp["test_dft_R0"][:1], dtype=torch.float64, device=device)
        R0_rot = torch.matmul(R0_one, Q_t.T)
        R0_tr = R0_one + shift_t

        # Verify P2-1 PyTorch batched Kabsch alignment matches exact NumPy kabsch_rmsd_batch
        P_k = torch.tensor(data_asp["test_dft_R_star"][:16], dtype=torch.float32, device=device)
        Q_k = torch.tensor(data_asp["test_dft_R0"][:16], dtype=torch.float32, device=device)
        P_kc = P_k - P_k.mean(dim=1, keepdim=True)
        Q_kc = Q_k - Q_k.mean(dim=1, keepdim=True)
        P_al = c3._kabsch_align_batch_torch(P_kc, Q_kc)
        rmsd_torch = torch.sqrt(((P_al - Q_kc) ** 2).sum(dim=-1).mean(dim=-1)).cpu().numpy()
        rmsd_np = cm.kabsch_rmsd_batch(data_asp["test_dft_R_star"][:16], data_asp["test_dft_R0"][:16])
        kabsch_torch_err = float(np.max(np.abs(rmsd_torch - rmsd_np)))
        kabsch_torch_ok = kabsch_torch_err < 1e-5
        cand3_ok = cand3_ok and kabsch_torch_ok

        for arch in c3.CAND3_NEURAL_MODELS:
            cm.seed_everything(42)
            m = c3.IterativeConformerOptimizer(arch=arch, r_cut=data_asp["r_cut"]).to(device)
            pc = cm.count_params(m)
            cand3_params.append(pc["neural"])
            zln_ok, norms = cm.audit_zero_ln(m)
            expect_zln = arch in c3.CAND3_ZEROLN_MODELS
            zln_pass = (zln_ok == expect_zln) and (True if expect_zln else any("RMSNorm" in s for s in norms))

            # Verify active final_norm grad on B1/DyT/Derf AND zero dead params on hardened LoopedEGNNOpt
            m.train()
            m.zero_grad(set_to_none=True)
            R0_b = torch.tensor(data_asp["train_R0"][:8], dtype=torch.float32, device=device)
            Rs_b = torch.tensor(data_asp["train_R_star"][:8], dtype=torch.float32, device=device)
            out_g = m.unroll(R0_b, z_c3, n_steps=4, return_all_R=False)
            F.mse_loss(out_g["R_final"], Rs_b).backward()
            grad_info = check_nonzero_norm_grads(m, arch) if arch in ("opt_b1_rmsnorm", "opt_dyt", "opt_derf") else {}
            if arch == "opt_egnn_looped":
                dead_egnn = [
                    n for n, p in m.named_parameters()
                    if p.requires_grad and (p.grad is None or float(p.grad.detach().abs().max().item()) == 0.0)
                ]
                has_enc = isinstance(m.egnn_opt.encoder, cm.MolGeometryEncoder) and hasattr(m.egnn_opt, "edge_inf")
                grad_info = {"hardened_egnn_has_encoder_and_edge_inf": has_enc, "dead_params": dead_egnn}
                grad_pass = bool(has_enc and len(dead_egnn) == 0)
            else:
                grad_pass = (
                    bool(grad_info["has_final_norm_params"] and grad_info["all_norm_grads_nonzero"])
                    if grad_info
                    else True
                )

            # FP64 SE(3) equivariance, translation equivariance, and exact COM preservation over T=8 steps
            m64 = c3.IterativeConformerOptimizer(arch=arch, r_cut=data_asp["r_cut"]).to(device, torch.float64)
            m64.load_state_dict(m.state_dict())
            m64.eval()
            with torch.no_grad():
                r_base = m64.unroll(R0_one, z_c3, n_steps=8)["R_final"]
                r_rot = m64.unroll(R0_rot, z_c3, n_steps=8)["R_final"]
                r_tr = m64.unroll(R0_tr, z_c3, n_steps=8)["R_final"]
            so3_err = float((r_rot - torch.matmul(r_base, Q_t.T)).abs().max().item())
            trans_err = float(((r_tr - shift_t) - r_base).abs().max().item())
            com_drift = float((r_base.mean(dim=1) - R0_one.mean(dim=1)).norm().item())
            sym_pass = (so3_err < 1e-5) and (trans_err < 1e-6) and (com_drift < 1e-12)

            # 20-step training smoke + T=256 unroll + external RDKit MMFF94s evaluation
            m_tr, tr_info = c3.train_cand3_model(
                arch=arch, data=data_asp, device=device, seed=42, lr=1e-3, steps=20, batch_size=16, t_train=16
            )
            with tempfile.TemporaryDirectory() as tmpd:
                ev = c3.evaluate_cand3_external_mmff(
                    m_tr, data_asp, device, split="test_dft", out_dir=Path(tmpd),
                    tag=f"smoke_{arch}", horizons=(16, 64, 256),
                )
            t16 = ev["horizons"]["T16"]
            t256 = ev["horizons"]["T256"]
            eval_schema_ok = (
                (ev.get("ignore_interfrag_interactions") is False)
                and ("memorizer_1template_baseline" in ev)
                and ("classical_baselines" in ev)
                and ("basin_fid_pct_lt_0.25A" in t16)
                and ("conv_and_basin_pct" in t16)
                and ("abs_delta_E_mean_valid" in t16)
                and (t16.get("ms_per_conformer_B100_throughput") is not None)
                and (t16.get("ms_per_conformer_B1_latency") is not None)
            )
            smoke_pass = (
                (tr_info["nan_steps"] == 0)
                and (tr_info["n_skipped_nonfinite"] == 0)
                and (t256["norm_ratio_T_over_16"] is not None)
                and math.isfinite(t256["norm_ratio_T_over_16"])
                and eval_schema_ok
            )
            arch_pass = bool(zln_pass and grad_pass and sym_pass and smoke_pass)
            cand3_ok = cand3_ok and arch_pass
            cand3_res[arch] = {
                "params": pc,
                "zero_ln_pass": zln_pass,
                "found_norms": norms,
                "so3_max_err_A": so3_err,
                "trans_max_err_A": trans_err,
                "com_drift_fp64_A": com_drift,
                "norm_grad_check": grad_info,
                "ms_per_train_step": tr_info["ms_per_train_step"],
                "nan_steps": tr_info["nan_steps"],
                "n_skipped_nonfinite": tr_info["n_skipped_nonfinite"],
                "smoke_T16_mmff": t16,
                "smoke_T256_mmff": t256,
                "first_step": ev["first_step"],
                "pass": arch_pass,
            }

        p3_min, p3_max = min(cand3_params), max(cand3_params)
        p3_spread = 100.0 * (p3_max - p3_min) / float(np.mean(cand3_params))
        cand3_ok = cand3_ok and (p3_spread <= 2.0)
        _record(
            "7_cand3_conformer_opt",
            {
                "parity_spread_pct": round(p3_spread, 2),
                "neural_param_range": [p3_min, p3_max],
                "kabsch_align_torch_max_err_A": kabsch_torch_err,
                "models": cand3_res,
            },
            cand3_ok,
        )

    out_path = BASE_DIR / "unit_test_exp18.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== ALL UNIT TESTS {'PASSED' if report['all_passed'] else 'FAILED'} -> {out_path} ===")
    if not report["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    run_all_tests()
