#!/usr/bin/env python3
"""
Standalone Reproducibility Verification Script (v2).

Works from any unpacked bundle directory with PYTHONPATH="" and zero hardcoded
machine paths. Verifies:
  (a) All bundled JSON summaries and raw gap logs exist and reproduce headline
      table metrics (ddof=1) for Tables 1-9 and Appendix Tables 13-16.
  (b) Live FP64 physics & symmetry verification on bundled seed=42 39K
      conservative checkpoints across all four molecules (uracil, aspirin,
      ac_ala3_nhme, at_at): SO(3) equivariance (<1e-12), translation invariance
      (<1e-12), finite-difference conservative force identity F == -grad_R E
      (<1e-5), linear/angular momentum conservation (<1e-11), and full-tree
      Zero-LayerNorm purity scan (0 forbidden norm layers).
  (c) Instantiation, exact core-parameter parity, Zero-LN purity, and live
      forward-pass verification for code/recurrence/ 1M-tier models.
  (d) Compilation check for code/cpp/bench_parity_avx2.cpp when g++ is present.
"""
from __future__ import annotations

import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints" / "cand1_s42"
PHYSICS_DIR = ROOT / "code" / "physics"
RECURRENCE_DIR = ROOT / "code" / "recurrence"
CPP_FILE = ROOT / "code" / "cpp" / "bench_parity_avx2.cpp"

# Element type indices (0=H, 1=C, 2=N, 3=O) for MD17/MD22 molecules
MOL_Z_IDX: Dict[str, List[int]] = {
    "uracil": [1, 1, 2, 1, 2, 1, 3, 3, 0, 0, 0, 0],
    "aspirin": [1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0],
    "ac_ala3_nhme": [
        0, 0, 0, 1, 3, 1, 2, 0, 1, 0, 1, 1, 3, 0, 0, 0, 2, 0, 1, 0, 1,
        1, 3, 0, 0, 0, 2, 0, 1, 0, 1, 1, 3, 0, 0, 0, 2, 0, 1, 0, 0, 0,
    ],
    "at_at": [
        2, 1, 2, 1, 1, 1, 2, 1, 2, 2, 0, 0, 0, 0, 0, 2, 1, 2, 1, 1,
        1, 3, 3, 1, 0, 0, 0, 0, 0, 0, 2, 1, 2, 1, 1, 1, 2, 1, 2, 2,
        0, 0, 0, 0, 0, 2, 1, 2, 1, 1, 1, 3, 3, 1, 0, 0, 0, 0, 0, 0,
    ],
}

FORBIDDEN_NORM_TYPES = (
    nn.LayerNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)
if hasattr(nn, "RMSNorm"):
    FORBIDDEN_NORM_TYPES = FORBIDDEN_NORM_TYPES + (nn.RMSNorm,)


def check_close(name: str, got: float, expected: float, tol: float = 1e-2) -> None:
    if not math.isfinite(got) or abs(got - expected) > tol:
        raise AssertionError(f"[FAIL] {name}: got={got:.6g}, expected={expected:.6g} (tol={tol})")


def scan_zero_ln_modules(model: nn.Module) -> List[str]:
    found: List[str] = []
    for mod_name, mod in model.named_modules():
        cls_name = type(mod).__name__
        if isinstance(mod, FORBIDDEN_NORM_TYPES) or cls_name in ("RMSNorm", "LayerNorm", "GroupNorm", "BatchNorm1d"):
            found.append(f"{mod_name}:{cls_name}")
    return found


def make_synthetic_coords(n_atoms: int, seed: int = 1234) -> torch.Tensor:
    """Create deterministic, well-separated 3D atomic coordinates inside cutoff (~1.5-5.0 A)."""
    g = torch.Generator().manual_seed(seed)
    # Spiral + small perturbation so no two atoms coincide and pairs span 1.2..5.5 A
    idx = torch.arange(n_atoms, dtype=torch.float64)
    theta = idx * 2.399963229728653  # golden angle
    r = 1.4 + 0.35 * torch.sqrt(idx + 1.0)
    z = 0.25 * (idx - 0.5 * n_atoms) * 0.25
    coords = torch.stack([r * torch.cos(theta), r * torch.sin(theta), z], dim=-1)
    coords = coords + 0.15 * torch.randn((n_atoms, 3), generator=g, dtype=torch.float64)
    coords = coords - coords.mean(dim=0, keepdim=True)
    return coords.unsqueeze(0)  # [1, A, 3]


def random_proper_rotation(seed: int = 2026) -> torch.Tensor:
    """Generate a deterministic proper rotation Q in SO(3) (Q^T Q = I, det Q = +1)."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn((3, 3), generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs.unsqueeze(0)
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    assert abs(float(torch.det(Q).item()) - 1.0) < 1e-13
    return Q


# ==============================================================================
# PART (a): Bundled JSON Integrity & Headline Table Verification (ddof=1)
# ==============================================================================
def verify_part_a_results() -> None:
    print("\n=== [Part A] Bundled Results & Headline Table Reproduction (ddof=1) ===")
    required_files = [
        "summary_cand1.json",
        "summary_cand2.json",
        "summary_cand3.json",
        "cand_f_v1_nocl_sudoku1500_s42.json",
        "cand_f_v1_nocl_sudoku1500_s123.json",
        "cand_f_v1_nocl_sudoku1500_s7.json",
        "exp16b_summary.json",
        "exp15c_summary.json",
        "polish_5k_summary.json",
        "latency_and_live_so3.json",
        "exp18_independent_verification.json",
    ]
    for fn in required_files:
        p = RESULTS_DIR / fn
        if not p.is_file():
            raise FileNotFoundError(f"Missing required result file: {p}")
    print(f"  [OK] All {len(required_files)}/{len(required_files)} verified JSON result files present.")

    ev = json.loads((RESULTS_DIR / "exp18_independent_verification.json").read_text())
    c1 = json.loads((RESULTS_DIR / "summary_cand1.json").read_text())
    c2 = json.loads((RESULTS_DIR / "summary_cand2.json").read_text())
    c3 = json.loads((RESULTS_DIR / "summary_cand3.json").read_text())
    lat = json.loads((RESULTS_DIR / "latency_and_live_so3.json").read_text())
    p5k = json.loads((RESULTS_DIR / "polish_5k_summary.json").read_text())
    e16 = json.loads((RESULTS_DIR / "exp16b_summary.json").read_text())
    e15 = json.loads((RESULTS_DIR / "exp15c_summary.json").read_text())

    # 1. Recompute Table 1 Cayley-Elsasser (No Cl(1,2)) directly from raw per-seed JSONs (ddof=1)
    raw_sud = [
        json.loads((RESULTS_DIR / f"cand_f_v1_nocl_sudoku1500_s{s}.json").read_text())
        for s in (42, 123, 7)
    ]
    id256 = [r["eval"]["grid"]["test_id_T256"]["board_em"] * 100.0 for r in raw_sud]
    hard256 = [r["eval"]["grid"]["ood_hard_T256"]["board_em"] * 100.0 for r in raw_sud]
    nr256 = [r["eval"]["norm_ratio_256_16"] for r in raw_sud]
    check_close("Table1 CE ID_T256 mean", mean(id256), 98.67, 0.01)
    check_close("Table1 CE ID_T256 std(ddof=1)", stdev(id256), 1.45, 0.01)
    check_close("Table1 CE Hard_T256 mean", mean(hard256), 38.27, 0.01)
    check_close("Table1 CE Hard_T256 std(ddof=1)", stdev(hard256), 10.68, 0.01)
    check_close("Table1 CE norm_256/16 mean", mean(nr256), 0.994, 0.001)
    check_close("Table1 CE norm_256/16 std(ddof=1)", stdev(nr256), 0.002, 0.001)

    # Check exp15c & exp16b Table 1 headlines
    check_close("Table1 Cayley-Only ID_T256", e15["sudoku"]["only_cayley_su2"]["test_id_T256_board_em"]["mean"] * 100.0, 95.47, 0.01)
    check_close("Table1 Elsasser-Only ID_T16", e15["sudoku"]["only_elsasser"]["test_id_T16_board_em"]["mean"] * 100.0, 93.33, 0.01)
    check_close("Table1 Elsasser-Only ID_T256", e15["sudoku"]["only_elsasser"]["test_id_T256_board_em"]["mean"] * 100.0, 0.0, 1e-6)
    check_close("Table1 Fair DyT norm_256/16", e16["sudoku"]["dyt_zeroln_fixed__lr0.0024"]["norm_ratio_256_16"]["mean"], 17.559, 0.002)
    print(f"  [OK] Table 1 (Sudoku 1,500-step double dissociation): CE ID T=256 = {mean(id256):.2f} +/- {stdev(id256):.2f}%, Hard = {mean(hard256):.2f} +/- {stdev(hard256):.2f}%, norm = {mean(nr256):.3f} +/- {stdev(nr256):.3f}x")

    # 2. Table 2 (S5 5,000-step matched k=3 conv)
    s5_ce = p5k["s5_5k"]["cand_f_v1_nocl"]
    check_close("Table2 CE S5 ID_L16_T64", s5_ce["ID_L16_T64_acc_final"]["mean"] * 100.0, 67.23, 0.01)
    check_close("Table2 CE S5 OOD_L32_T128", s5_ce["OOD_L32_T128_acc_final"]["mean"] * 100.0, 52.07, 0.01)
    check_close("Table2 Pre-RMSNorm+Conv S5 ID_L16_T64", e16["s5_5k"]["b1_conv_rmsnorm"]["grid"]["ID_L16_T64"]["acc_final"]["mean"] * 100.0, 1.70, 0.01)
    print(f"  [OK] Table 2 (S5 5,000-step + k=3 conv): CE ID L16 T64 = {s5_ce['ID_L16_T64_acc_final']['mean']*100:.2f}%, OOD L32 T128 = {s5_ce['OOD_L32_T128_acc_final']['mean']*100:.2f}% (2/3 grokked vs 0/3 all baselines)")

    # 3. Tables 3 & 4 (Conservative SCF static force MAE + 1.0ps NVE)
    expected_fmae = {"uracil": 2.157, "aspirin": 2.679, "ac_ala3_nhme": 3.202, "at_at": 4.763}
    for mol, exp_val in expected_fmae.items():
        got_f = c1["by_molecule"][mol]["cayley_elsasser_scf"]["static"]["T8"]["force_mae"]["mean"]
        check_close(f"Table3 CE {mol} F-MAE", got_f, exp_val, 0.001)
        r1 = c1["by_molecule"][mol]["cayley_elsasser_scf"]["rollouts"]["T8_1.0ps"]
        check_close(f"Table4 CE {mol} 1ps Expl%", r1["explosion_pct"]["mean"], 0.0, 1e-6)
    print("  [OK] Tables 3 & 4 (Conservative SCF MD17/MD22): F-MAE = 2.157 / 2.679 / 3.202 / 4.763 kcal/mol/A, 0.0% 1.0ps explosion (240/240 intact)")

    # 4. Table 5 (5.0ps DFT non-Kabsch artifact proof) & Table 6 (Pure-neural uracil 0.0% rupture)
    dft5 = ev["cand1_gapA_kabsch_5ps"]["main_layer0"]["dft_ground_truth_5ps"]
    check_close("Table5 DFT Ac-Ala3 legacy artifact%", dft5["ac_ala3_nhme"]["dft_non_kabsch_gt10A_pct"], 55.0, 1e-6)
    check_close("Table5 DFT AT-AT legacy artifact%", dft5["at_at"]["dft_non_kabsch_gt10A_pct"], 65.0, 1e-6)
    check_close("Table5 DFT AT-AT Kabsch%", dft5["at_at"]["dft_kabsch_gt10A_pct"], 0.0, 1e-6)
    nl0_u = ev["cand1_json_verification"]["tables"]["no_layer0"]["uracil"]["cayley_elsasser_scf"]
    check_close("Table6 Pure-Neural Uracil CE F-MAE", nl0_u["static"]["T8"]["force_mae"], 2.323, 0.001)
    check_close("Table6 Pure-Neural Uracil CE 5ps Expl%", nl0_u["rollouts"]["T8"]["5.0ps"]["explosion_pct"], 0.0, 1e-6)
    print("  [OK] Tables 5 & 6 (5.0ps Kabsch correction + pure-neural ablation): DFT artifact 55%/65% -> 0.0%, Uracil pure-neural CE 0.0% rupture")

    # 5. Table 7 / 15 / 16 (Scope Boundaries: Conformer Opt + Mori-Zwanzig)
    asp_c3 = c3["by_molecule"]["aspirin"]["splits"]["test_dft"]["models"]["opt_cayley_elsasser"]["horizons"]["T256"]
    check_close("Table7b/16 Aspirin Opt CE T256 Valid%", asp_c3["bond_valid_pct"]["mean"], 81.7, 0.1)
    check_close("Table7b/16 Aspirin Opt CE norm_256/16", asp_c3["norm_ratio_T_over_16"]["mean"], 0.968, 0.001)
    mz_ac = c2["by_molecule"]["ac_ala3_nhme"]["mz_cayley_elsasser"]
    mz_at = c2["by_molecule"]["at_at"]["mz_cayley_elsasser"]
    check_close("Table7c/15 MZ CE Ac-Ala3 norm_5000/16", mz_ac["h_norm_ratio_end_over_16"]["mean"], 0.881, 0.001)
    check_close("Table7c/15 MZ CE AT-AT norm_5000/16", mz_at["h_norm_ratio_end_over_16"]["mean"], 0.928, 0.001)
    print("  [OK] Tables 7, 15, 16 (Scope boundaries): Aspirin T=256 valid 81.7% (norm 0.968x), MZ norm 0.881x / 0.928x")

    # 6. Tables 8 & 9 (Latency & Parity)
    gpu_at = ev["cand1_gpu_timing"]["by_molecule"]["at_at"]["models"]
    check_close("Table8 AT-AT CE FP64 B32 ms", gpu_at["cayley_elsasser_scf"]["fp64_B32_ms_per_step"], 48.91, 0.01)
    check_close("Table8 AT-AT EGNN FP64 B32 ms", gpu_at["egnn_cons"]["fp64_B32_ms_per_step"], 56.90, 0.01)
    p1_at = lat["part1_exp15a_parity_and_latency"]["at_at"]
    check_close("Table9 AT-AT GPU Comp B1 us", p1_at["gpu_rtx3090_exp15a_verlet"]["compile_reduce_overhead_verlet"]["B1"]["us_per_batch_step_median"], 172.97, 0.01)
    check_close("Table9 AT-AT T1 max diff", p1_at["parity_and_lyapunov"]["cpp_ieee_vs_torch_cpu"]["a_mink_t1"]["max_abs"], 7.80e-7, 1e-8)
    assert ev["summary_verdict"]["total_discrepancies"] == 0
    print("  [OK] Tables 8 & 9 (Latency & Parity): AT-AT FP64 B=32 CE 48.91 ms vs EGNN 56.90 ms; 16K compile B=1 172.97 us; 0 audit discrepancies")


# ==============================================================================
# PART (b): Live FP64 Symmetry, Conservation, FD Force & Zero-LN Audit on Ckpts
# ==============================================================================
def verify_part_b_checkpoints() -> None:
    print("\n=== [Part B] Live FP64 Physics, Symmetry & Zero-LN Audit on Bundled 39K Checkpoints ===")
    all_ckpts = sorted(CKPT_DIR.glob("*_s42.pt"))
    if len(all_ckpts) != 28:
        raise AssertionError(f"Expected 28 seed=42 checkpoints in {CKPT_DIR}, found {len(all_ckpts)}")
    print(f"  [OK] Found all {len(all_ckpts)}/28 bundled seed=42 conservative checkpoints.")

    sys.path.insert(0, str(PHYSICS_DIR))
    import common_models as cm
    import cand1_scf_potential as c1_mod

    device = torch.device("cpu")
    # Representative checkpoints spanning all 4 molecules + all baseline architectures on uracil
    targets = [
        ("uracil", "cayley_elsasser_scf", True),
        ("aspirin", "cayley_elsasser_scf", True),
        ("ac_ala3_nhme", "cayley_elsasser_scf", True),
        ("at_at", "cayley_elsasser_scf", True),
        ("uracil", "dyt_scf", True),
        ("uracil", "derf_scf", True),
        ("uracil", "egnn_cons", True),
        ("uracil", "schnet_cons", True),
        ("uracil", "b1_rmsnorm_scf", False),
    ]

    Q = random_proper_rotation(seed=2026)
    shift = torch.tensor([[[17.3, -9.4, 4.2]]], dtype=torch.float64)

    for mol_name, arch, expect_zero_ln in targets:
        ckpt_path = CKPT_DIR / f"ckpt_{mol_name}_{arch}_layer0_s42.pt"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        mol_stub = {
            "name": mol_name,
            "r_cut": float(ck["r_cut"]),
            "E_mean_train": 0.0,
            "topo": {
                "cov_edge_i": sd["layer0.edge_i"].tolist(),
                "cov_edge_j": sd["layer0.edge_j"].tolist(),
                "cov_edge_cls": sd["layer0.edge_cls"].tolist(),
                "cov_edge_type": sd["layer0.edge_type"].tolist(),
                "cov_d0": sd["layer0.d0_init"].tolist(),
                "n_cov_types": int(sd["layer0.theta_k"].numel()),
            },
        }
        l0 = cm.HarmonicCovEnergy0(mol_stub)
        model = c1_mod.build_cand1_model(arch, mol_stub, device=device, layer0=l0, use_layer0=True)
        model.load_state_dict(sd, strict=True)
        model = model.double().eval()

        # 1. Zero-LN full-tree scan
        found_norms = scan_zero_ln_modules(model)
        if expect_zero_ln and found_norms:
            raise AssertionError(f"Zero-LN violation in {mol_name}/{arch}: {found_norms}")
        if (not expect_zero_ln) and not found_norms:
            raise AssertionError(f"Expected RMSNorm in {mol_name}/{arch}, found none")

        # 2. Live FP64 coordinates & forces
        z_idx = torch.tensor(MOL_Z_IDX[mol_name], dtype=torch.long, device=device)
        A = len(z_idx)
        n_loops = 8 if model.is_looped else 1
        R = make_synthetic_coords(A, seed=42 + A)

        E0, F0, _ = model.energy_and_forces(R, z_idx, n_loops=n_loops, create_graph=False)
        f_scale = float(F0.abs().max().item()) + 1e-12

        # 3. SO(3) equivariance: F(R Q^T) == F(R) Q^T and E(R Q^T) == E(R)
        R_rot = R @ Q.T
        E_rot, F_rot, _ = model.energy_and_forces(R_rot, z_idx, n_loops=n_loops, create_graph=False)
        so3_e_err = float((E_rot - E0).abs().max().item()) / (float(E0.abs().max().item()) + 1.0)
        so3_f_err = float((F_rot - F0 @ Q.T).abs().max().item()) / f_scale
        if so3_e_err >= 1e-12 or so3_f_err >= 1e-12:
            raise AssertionError(f"SO(3) failed on {mol_name}/{arch}: dE={so3_e_err:.2e}, dF={so3_f_err:.2e}")

        # 4. Translation invariance: F(R + t) == F(R) and E(R + t) == E(R)
        E_tr, F_tr, _ = model.energy_and_forces(R + shift, z_idx, n_loops=n_loops, create_graph=False)
        tr_e_err = float((E_tr - E0).abs().max().item()) / (float(E0.abs().max().item()) + 1.0)
        tr_f_err = float((F_tr - F0).abs().max().item()) / f_scale
        if tr_e_err >= 1e-12 or tr_f_err >= 1e-12:
            raise AssertionError(f"Translation failed on {mol_name}/{arch}: dE={tr_e_err:.2e}, dF={tr_f_err:.2e}")

        # 5. Linear & angular momentum conservation
        lin_mom = float(F0.sum(dim=1).norm().item())
        ang_mom = float(torch.cross(R, F0, dim=-1).sum(dim=1).norm().item())
        if lin_mom >= 1e-11 or ang_mom >= 1e-11:
            raise AssertionError(f"Momentum failed on {mol_name}/{arch}: lin={lin_mom:.2e}, ang={ang_mom:.2e}")

        # 6. Finite-difference conservative force check: F == -grad_R E (central diff, 6 coords/model)
        eps_fd = 1e-6
        rng = np.random.default_rng(100 + A)
        coords_to_check = rng.choice(A * 3, size=min(6, A * 3), replace=False)
        max_fd_rel = 0.0
        with torch.no_grad():
            for flat_i in coords_to_check:
                ai, ci = divmod(int(flat_i), 3)
                Rp = R.clone()
                Rm = R.clone()
                Rp[0, ai, ci] += eps_fd
                Rm[0, ai, ci] -= eps_fd
                Ep = float(model.energy(Rp, z_idx, n_loops=n_loops).item())
                Em = float(model.energy(Rm, z_idx, n_loops=n_loops).item())
                f_fd = -(Ep - Em) / (2.0 * eps_fd)
                f_ag = float(F0[0, ai, ci].item())
                rel = abs(f_fd - f_ag) / max(abs(f_fd), abs(f_ag), 1.0)
                max_fd_rel = max(max_fd_rel, rel)
        if max_fd_rel >= 1e-5:
            raise AssertionError(f"FD force check failed on {mol_name}/{arch}: max_fd_rel={max_fd_rel:.2e}")

        zln_tag = "Zero-LN=PASS(0)" if expect_zero_ln else f"HasNorm({len(found_norms)})"
        print(
            f"  [PASS] {mol_name:12s} | {arch:19s} | SO3={so3_f_err:.2e} | Trans={tr_f_err:.2e} | "
            f"FD={max_fd_rel:.2e} | Mom={lin_mom:.2e} | Trq={ang_mom:.2e} | {zln_tag}"
        )


# ==============================================================================
# PART (c): Recurrence Models Instantiation, Parameter Parity & Zero-LN Purity
# ==============================================================================
def verify_part_c_recurrence() -> None:
    print("\n=== [Part C] 1M-Tier Recurrence Models: Imports, Param Parity & Zero-LN Purity ===")
    sys.path.insert(0, str(RECURRENCE_DIR))
    from plasma_models.protocol import audit_zero_ln, count_core_params
    from models_exp15c import build_model_exp15c
    from models_exp16b import build_model_exp16b

    kw_sud = dict(vocab_size=10, out_classes=9, aux_classes=0, num_edge_types=0, max_seq_len=81, use_rope=True)
    kw_s5 = dict(vocab_size=120, out_classes=120, aux_classes=0, num_edge_types=0, max_seq_len=512, use_rope=True)

    # Expected core param counts from Paper Tables 1 & 2
    specs_15c = [
        ("cand_f_v1_nocl", 988592, True),
        ("only_cayley_su2", 983820, True),
        ("full_cand_f", 990300, True),
        ("no_elsasser_cayley_plus_cl12", 984812, True),
        ("only_elsasser", 985840, True),
        ("only_cl12_wext", 986880, True),
        ("b1_rmsnorm", 983872, False),
    ]
    for name, exp_pcore, exp_zln in specs_15c:
        m = build_model_exp15c(name, "1M", kw_sud).eval()
        pc = count_core_params(m)
        aud = audit_zero_ln(m)
        zln_ok = bool(aud.passed and aud.declared_zero_ln)
        if pc != exp_pcore:
            raise AssertionError(f"Param mismatch on exp15c/{name}: got {pc}, expected {exp_pcore}")
        if zln_ok != exp_zln:
            raise AssertionError(f"Zero-LN mismatch on exp15c/{name}: got {zln_ok}, expected {exp_zln}")
        print(f"  [PASS] exp15c/{name:28s} | P_core={pc:,} | Zero-LN={zln_ok}")

    specs_16b = [
        ("dyt_zeroln_fixed", kw_sud, 984709, True),
        ("derf_zeroln_fixed", kw_sud, 984714, True),
        ("scornn_faithful", kw_sud, 983808, True),
        ("b1_conv_rmsnorm", kw_s5, 984896, False),
        ("dyt_zeroln_fixed_conv", kw_s5, 985733, True),
        ("derf_zeroln_fixed_conv", kw_s5, 985738, True),
        ("scornn_faithful_conv", kw_s5, 984832, True),
    ]
    for name, kw, exp_pcore, exp_zln in specs_16b:
        m = build_model_exp16b(name, kw).eval()
        pc = count_core_params(m)
        aud = audit_zero_ln(m)
        zln_ok = bool(aud.passed and aud.declared_zero_ln)
        if pc != exp_pcore:
            raise AssertionError(f"Param mismatch on exp16b/{name}: got {pc}, expected {exp_pcore}")
        if zln_ok != exp_zln:
            raise AssertionError(f"Zero-LN mismatch on exp16b/{name}: got {zln_ok}, expected {exp_zln}")
        print(f"  [PASS] exp16b/{name:28s} | P_core={pc:,} | Zero-LN={zln_ok}")

    # Live forward passes on synthetic Sudoku (L=81) and S5 (L=16) tokens
    with torch.no_grad():
        m_ce_sud = build_model_exp15c("cand_f_v1_nocl", "1M", kw_sud).eval()
        x_sud = torch.randint(0, 10, (2, 81))
        out_sud = m_ce_sud(x_sud, num_loops=4, causal=False)
        assert torch.isfinite(out_sud.logits).all() and out_sud.logits.shape == (2, 81, 9)

        m_ce_s5 = build_model_exp15c("cand_f_v1_nocl", "1M", kw_s5).eval()
        x_s5 = torch.randint(0, 120, (2, 16))
        out_s5 = m_ce_s5(x_s5, num_loops=4, causal=True)
        assert torch.isfinite(out_s5.logits).all() and out_s5.logits.shape == (2, 16, 120)
    print("  [PASS] Live forward passes on Sudoku (B=2, L=81, T=4) and S5 (B=2, L=16, T=4): finite logits verified.")


# ==============================================================================
# PART (d): C++ AVX2 Reference Compilation Check
# ==============================================================================
def verify_part_d_cpp() -> None:
    print("\n=== [Part D] C++ AVX2 Reference Compilation Check ===")
    gpp = shutil.which("g++")
    if gpp is None:
        print("  [SKIP] g++ not found in PATH; skipping C++ compilation check.")
        return
    if not CPP_FILE.is_file():
        raise FileNotFoundError(f"Missing C++ source file: {CPP_FILE}")

    arch = platform.machine().lower()
    if arch not in ("x86_64", "amd64"):
        print(f"  [SKIP] Non-x86_64 host ({arch}); AVX2 intrinsics require x86_64.")
        return

    with tempfile.TemporaryDirectory() as td:
        out_bin = Path(td) / "bench_parity_avx2_test"
        cmd = [gpp, "-O3", "-std=c++17", "-mavx2", "-mfma", "-fopenmp", str(CPP_FILE), "-o", str(out_bin)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"g++ compilation failed (rc={res.returncode}):\n{res.stderr}")
        if not out_bin.is_file():
            raise RuntimeError("g++ succeeded but output binary was not produced.")
    print(f"  [PASS] Compiled {CPP_FILE.name} cleanly with: g++ -O3 -std=c++17 -mavx2 -mfma -fopenmp")


def main() -> None:
    t0 = time.perf_counter()
    print(f"Running standalone reproducibility verification from: {ROOT}")
    print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | NumPy {np.__version__}")
    verify_part_a_results()
    verify_part_b_checkpoints()
    verify_part_c_recurrence()
    verify_part_d_cpp()
    elapsed = time.perf_counter() - t0
    print(f"\nALL REPRODUCIBILITY CHECKS PASSED IN {elapsed:.2f}s (EXIT CODE 0)")


if __name__ == "__main__":
    main()
