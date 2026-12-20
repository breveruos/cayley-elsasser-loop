# Zero-LayerNorm Cayley–Elsässer Looped Networks

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

> **Zero-LayerNorm Cayley–Elsässer Looped Networks: Causal Mechanism of Deep Recurrence and Conservative 3D Molecular Force Fields** (December 2026)  
> Breveruos Sheheade (`breveruos@sheheade.com`)

**Paper & Archival Record:** [Compiled PDF (`paper/Paper_v2.pdf`)](paper/Paper_v2.pdf) · [LaTeX Source (`paper/main.tex`)](paper/main.tex) · [Prior Archival Revision v1.2.0 (`10.5281/zenodo.25453925`)](https://doi.org/10.5281/zenodo.25453925) · [Zenodo Concept DOI (`10.5281/zenodo.25399849`)](https://doi.org/10.5281/zenodo.25399849)

![Conservative Zero-LN Cayley-Elsässer SCF Molecular Dynamics (39K params, N=500)](assets/preview_frame_mid.png)

*Midpoint frame from the 5-second animation ([assets/preview_5s.mp4](assets/preview_5s.mp4)) of isolated gas-phase (*in vacuo*) FP64 Velocity Verlet NVE rollouts (`seed=42`, single trajectories: Aspirin `#8` over `5.0 ps`, Ac-Ala3-NHMe `#7` over `1.0 ps`). Bottom-right overlays the `n=20` trajectory ensemble shadow-energy drift (`max 0.81%`, shaded IQR) alongside `Traj #8` (`0.53%`); bottom-left plots `Traj #8` `KE(t)/KE₀` (`~1.0×`) against `n=20` non-conservative/damped ensemble baselines (full 3-seed, 60-trajectory Aspirin `KE_late` is `1.122 ± 0.159` at `1.0 ps` and `1.300 ± 0.270` at `5.0 ps`; see table below).*

This repository contains the complete paper source, compiled PDF, all experimental code, verified multi-seed JSON summaries, all 28 `seed=42` conservative 39K-parameter molecular checkpoints, the C++ AVX2 full-Verlet parity reference, and a standalone CPU verification script (`verify_repro.py`) that reproduces every headline table and executes live FP64 symmetry, conservation, and Zero-LayerNorm purity checks.

---

## Architecture in Brief

- **Norm-preserving Cayley SU(2) spinor rotations and Dirac swap:** Double-angle Cayley $\mathrm{SU}(2)$ maps on 4D quaternion channels (paired with a norm-preserving Cayley Dirac swap on chiral pairs) maintain channel norms to FP64 machine precision ($\le 1.33 \times 10^{-15}$) with zero LayerNorm or RMSNorm layers, locking hidden-state norms across $16\times$ depth extrapolation ($T=16 \to 256$).
- **Schur-bounded Elsässer–Helicity retraction with linear-growth Ponderomotive SwiGLU (no $\mathrm{Cl}(1,2)$):** Applying the discrete Biot–Savart curl after the spinor rotation and retracting the magnetic shell to a conserved quadratic invariant unlocks non-Abelian group state tracking ($S_5$) when paired with dense linear-growth Ponderomotive SwiGLU; controlled ablations show that indefinite-signature $\mathrm{Cl}(1,2)$ multivector layers consistently degrade accuracy across tested benchmarks.
- **Strictly conservative $C^3$-cutoff looped SCF potential:** For 3D molecules, an $E(3)$-invariant scalar potential $E(\mathbf{R}; T) = E_{0,\mathrm{cov}}(\mathbf{R}) + E_\theta(\mathbf{R}; T)$ with exact autograd forces $\mathbf{F} = -\nabla_{\mathbf{R}} E$ ($\approx 39.2\mathrm{K}$ neural parameters, $T_{\mathrm{train}}=8$) guarantees exact $SO(3)$ equivariance, zero net linear and angular momentum, and shadow-Hamiltonian preservation under FP64 symplectic Velocity Verlet.

---

## Quick Verification (No External Downloads Required)

Clone the repository and run the standalone CPU verifier (passes in ~3 seconds with exit code `0`):

```bash
git clone https://github.com/breveruos/cayley-elsasser-loop.git
cd cayley-elsasser-loop
python3 verify_repro.py
```

`verify_repro.py` executes four end-to-end checks:

1. **Results & Headline Table Reproduction (`ddof=1`):** Verifies all 11 bundled JSON files exist and recomputes headline numbers for Tables 1–9 and Appendix Tables 13–16 directly from the raw JSON records.
2. **Live FP64 Physics & Symmetry Audit on Bundled Checkpoints:** Loads trained `seed=42` 39K conservative checkpoints across all four molecules (`uracil`, `aspirin`, `ac_ala3_nhme`, `at_at`) and verifies:
   - Exact $SO(3)$ force equivariance ($< 10^{-12}$),
   - Exact translation invariance ($< 10^{-12}$),
   - Finite-difference conservative force identity $\mathbf{F} = -\nabla_{\mathbf{R}} E$ ($< 10^{-5}$),
   - Total linear momentum $\|\sum_i \mathbf{F}_i\| < 10^{-11}$ and angular momentum $\|\sum_i \mathbf{R}_i \times \mathbf{F}_i\| < 10^{-11}$,
   - Full-tree Zero-LayerNorm module scan (`0` forbidden normalization layers on all declared Zero-LN architectures).
3. **Recurrence Model Instantiation, Parameter Parity & Zero-LN Purity:** Instantiates all 1M-tier models from `code/recurrence/models_exp15c.py` and `code/recurrence/models_exp16b.py` (with zero missing imports), confirms exact core parameter counts matching Tables 1–2, verifies Zero-LN purity, and executes live forward passes on synthetic Sudoku (`L=81`) and $S_5$ (`L=16`) batches.
4. **C++ AVX2 Reference Compilation:** Compiles `code/cpp/bench_parity_avx2.cpp` with `g++ -O3 -std=c++17` (enabling `-mavx2 -mfma -fopenmp` on x86_64 hosts) whenever `g++` is installed.

---

## Headline Results

All reported spreads use sample standard deviation (`ddof=1`, $n=3$ seeds: `42`, `123`, `7`) and match `paper/Paper_v2.pdf` and `verify_repro.py` verbatim.

### 1. Mechanistic 1M-Tier Zero-LN Shootout (Tables 1 & 2)

Matched 1M-tier models under unified initialization and learning rates: 1,500-step Sudoku ($T_{\mathrm{train}} \in [12, 20]$, 500 boards) and 5,000-step non-Abelian $S_5$ composition with matched $k=3$ causal convolution ($T_{\mathrm{train}} \in [10, 16]$, 1,000 sequences; grokked criterion: ID $L16\,T64 \ge 95\%$).

| Model (1M Tier) | Zero-LN | Sudoku ID $T{=}256$ | Sudoku Hard $T{=}256$ | Sudoku ‖h₂₅₆‖/‖h₁₆‖ | $S_5$ Grokked | $S_5$ ID $L16\,T64$ | $S_5$ OOD $L32\,T128$ | $S_5$ ‖h₁₂₈‖/‖h₁₆‖ |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Cayley–Elsässer (No Cl(1,2))** | Yes | **98.67 ± 1.45%** | **38.27 ± 10.68%** | **0.994 ± 0.002** | **2/3** | **67.23 ± 56.75%** | **52.07 ± 45.87%** | 1.035 ± 0.031† |
| Cayley SU(2) Only | Yes | 95.47 ± 0.92% | 37.60 ± 14.20% | 1.023 ± 0.008 | 0/3 | 1.20 ± 0.95% | 0.97 ± 0.38% | 0.998 ± 0.005† |
| Elsässer Only | Yes | 0.00 ± 0.00% | 0.00 ± 0.00% | 1.290 ± 0.098 | 0/3 | 9.30 ± 14.64% | 1.40 ± 0.70% | 1.133 ± 0.134† |
| Cayley–Elsässer + Cl(1,2) | Yes | 91.20 ± 7.41% | 11.07 ± 4.81% | 0.998 ± 0.003 | 0/3 | 1.20 ± 0.17% | 1.33 ± 0.35% | 1.002 ± 0.004† |
| Pre-RMSNorm (+Conv on $S_5$) | No | 3.20 ± 5.54% | 0.00 ± 0.00% | 14.318 ± 1.419 | 0/3 | 1.70 ± 0.60% | 0.97 ± 0.46% | 11.828 ± 5.699‡ |
| DyT (Fair, Zero-LN) | Yes | 0.00 ± 0.00% | 0.00 ± 0.00% | 17.559 ± 0.455 | 0/3 | 0.77 ± 0.31% | 0.80 ± 0.26% | 8.920 ± 0.323‡ |
| Derf (Fair, Zero-LN) | Yes | 0.00 ± 0.00% | 0.00 ± 0.00% | 17.811 ± 0.318 | 0/3 | 1.07 ± 0.55% | 0.77 ± 0.12% | 8.550 ± 0.086‡ |
| scoRNN-style (Fair, Zero-LN) | Yes | 0.00 ± 0.00% | 0.00 ± 0.00% | 9.220 ± 1.105 | 0/3 | 0.90 ± 0.30% | 0.60 ± 0.26% | 3.500 ± 0.229‡ |

*Notes:* On $S_5$, the two grokked Cayley–Elsässer (No Cl(1,2)) seeds reach `100.0%` ID $L16\,T64$ and `65.8%–89.5%` OOD $L32\,T128$. Elsässer Only solves in-distribution depth ($93.33 \pm 2.72\%$ Sudoku $T=16$; $99.6\%$ $S_5$ $T=16$ on seed 42) but collapses under extrapolation. Protocol disclosure: $S_5$ norm ratios are measured at $L=32$ (†) for the four top plasma ablations and at $L=48$ (‡) for the four fair baselines.

### 2. Conservative 39.2K SCF Molecular Dynamics on MD17 & MD22 (Tables 3–6, 8)

Isolated gas-phase (*in vacuo*) DFT trajectories under strictly non-overlapping chronological splits ($\ge 2{,}000$-frame temporal gaps avoiding random-split conformational leakage; $N_{\mathrm{train}}=500$, $T_{\mathrm{train}}=8$ looped vs. $T=1$ non-looped, $\approx 39.2\mathrm{K}$ neural parameters atop a 1–2/1–3 harmonic covalent prior $E_{0,\mathrm{cov}}$, $n=3$ seeds, 60 FP64 Velocity Verlet NVE rollouts/model at $1.0\,\mathrm{ps}$). *Scope:* this is a controlled low-data, lightweight pairwise-distance architectural probe of Zero-LN recurrence—not a condensed-phase/solvated biological validation or a SOTA force-field benchmark against $200\mathrm{K}\text{–}2\mathrm{M}$-parameter higher-body-order equivariant MLIPs (`NequIP`, `Allegro`, `MACE`).

| Molecule ($A$) | Model | Test Force MAE (kcal/mol/Å) | 1.0 ps Expl% (Intact) | 1.0 ps Kabsch (Å) | 1.0 ps $h(r)\;L_1$ | 1.0 ps $\mathrm{KE}_{\mathrm{late}}$ | 1.0 ps $\Delta E_{\mathrm{rel}}$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Uracil (12)** | **Cayley–Elsässer SCF** | **2.157 ± 0.225** | 0.0% (60/60) | 0.219 ± 0.005 | 0.0263 ± 0.0020 | 1.044 ± 0.004 | 6.41e-3 |
| | Pre-RMSNorm SCF | 2.282 ± 0.216 | 0.0% (60/60) | 0.213 ± 0.002 | 0.0257 ± 0.0048 | 1.062 ± 0.003 | 6.26e-3 |
| | DyT SCF / Derf SCF | 4.105 / 3.934 | 0.0% / 0.0% | 0.228 / 0.230 | 0.0347 / 0.0339 | 1.068 / 1.062 | 6.07e-3 / 5.95e-3 |
| | Conservative EGNN / SchNet | 3.132 / 2.998 | 0.0% / 0.0% | 0.214 / **0.213** | **0.0256** / 0.0303 | 1.077 / 1.059 | 6.58e-3 / 6.44e-3 |
| **Aspirin (21)** | **Cayley–Elsässer SCF** | **2.679 ± 0.081** | 0.0% (60/60) | 0.785 ± 0.016 | 0.0382 ± 0.0025 | 1.122 ± 0.159 | 4.23e-3 |
| | Pre-RMSNorm SCF | 3.037 ± 0.103 | 0.0% (60/60) | 0.795 ± 0.040 | 0.0459 ± 0.0078 | 1.042 ± 0.037 | 4.15e-3 |
| | DyT SCF / Derf SCF | 2.775 / 4.694 | 0.0% / 0.0% | **0.703** / 0.854 | **0.0288** / 0.0664 | 1.024 / 0.973 | 3.98e-3 / 3.57e-3 |
| | Conservative EGNN / SchNet | 4.157 / 4.139 | 1.7% / 0.0% | 0.967 / 0.918 | 0.0736 / 0.0660 | 1.168 / 1.061 | 4.43e-3 / 4.35e-3 |
| **Ac-Ala3-NHMe (42)** | **Cayley–Elsässer SCF** | 3.202 ± 0.519 | 0.0% (60/60) | **1.529 ± 0.153** | **0.1006 ± 0.0133** | 1.306 ± 0.215 | 1.56e-2 |
| | Pre-RMSNorm SCF | 4.110 ± 0.986 | 0.0% (60/60) | 1.708 ± 0.198 | 0.1413 ± 0.0396 | 1.376 ± 0.254 | 4.13e-1 |
| | DyT SCF / Derf SCF | 3.240 / **3.048** | 0.0% / 0.0% | 1.620 / 1.665 | 0.1409 / 0.1279 | 1.355 / 1.339 | 1.86e-2 / 1.68e-2 |
| | Conservative EGNN / SchNet | 4.316 / 4.494 | 0.0% / 28.3% | 1.724 / 1.952 | 0.1481 / 0.1525 | 1.221 / 2.023 | 1.57e-2 / 4.46e-1 |
| **AT-AT (60)** | **Cayley–Elsässer SCF** | **4.763 ± 0.400** | 0.0% (60/60) | 1.324 ± 0.096 | **0.0453 ± 0.0030** | 1.014 ± 0.030 | 9.43e-3 |
| | Pre-RMSNorm SCF | 6.793 ± 0.521 | 0.0% (60/60) | 1.758 ± 0.126 | 0.0678 ± 0.0063 | 1.131 ± 0.085 | 1.02e-2 |
| | DyT SCF / Derf SCF | 5.432 / 5.340 | 0.0% / 0.0% | 1.282 / **1.245** | 0.0499 / 0.0519 | 1.032 / 1.042 | 8.46e-3 / 8.52e-3 |
| | Conservative EGNN / SchNet | 5.674 / 6.571 | 3.3% / 23.3% | 1.852 / 2.120 | 0.0753 / 0.0824 | 1.123 / 1.513 | 8.87e-3 / 6.08e-1 |

*Additional verified findings:*
- **Center-of-mass drift:** 3-seed molecule mean $\le 1.41 \times 10^{-14}\,\text{Å}$ (single-seed max $1.69 \times 10^{-14}\,\text{Å}$) across all 240 Cayley–Elsässer SCF trajectories at $1.0\,\mathrm{ps}$.
- **Pure-neural ablation (`--no-layer0`, `seed=42`, Table 6):** Without $E_{0,\mathrm{cov}}$, Cayley–Elsässer SCF achieves the lowest force MAE on both uracil (`2.323`) and aspirin (`3.205` kcal/mol/Å) and is the sole `0.0%`-rupture survivor over `5.0 ps` on uracil (vs. `10%–100%` rupture for all five baselines), whereas all six pure-neural models suffer high bond rupture (`35%–95%`) on flexible aspirin without the covalent prior.
- **5.0 ps Kabsch correction, baseline wins & H-bond limit (Tables 3–5):** Proper Kabsch alignment eliminates a lab-frame rotational artifact that falsely flagged exact DFT ground truth (`55.0%` Ac-Ala3-NHMe, `65.0%` AT-AT `→ 0.0%`) and `6/7` `5.0 ps` Ac-Ala3-NHMe models (`→ 0.0%`) as exploded. However, at $N=500$ and `39.2K` params, `0/7` models pass the strict `< 0.30 Å` AT-AT Watson–Crick H-bond gate and non-covalent AT-AT base pairs still physically dissociate over `5.0 ps` (`65%–100%` whole-dimer Kabsch `> 10 Å`, `0%` monomer bond rupture). Simpler Zero-LN baselines also win specific metrics (`Derf SCF` edges Ac-Ala3 static F-MAE `3.048` vs. `3.202` and AT-AT `1.0 ps` Kabsch/WC-MAE; `DyT SCF` edges Aspirin `1.0 ps` & `5.0 ps` Kabsch/$h(r)$ and `5.0 ps` kinetic balance), while neural $E_\theta$ cuts $E_{0,\mathrm{cov}}$-only force MAE (`8.11–9.35`) by `2.0–4.3×`.
- **Eager-mode GPU latency, forward-kernel fusion & Lyapunov horizon (Tables 8–9):** Unfused eager conservative Cayley–Elsässer SCF ($-\nabla_{\mathbf{R}} E$) is Python kernel-launch-bound at $B=1$ (`46.49–47.96 ms` on RTX 3090 vs. `2.14–10.53 ms` for baselines), reaching a batched FP64 crossover over conservative EGNN only on AT-AT at $B=32$ (`48.91 ms` vs. `56.90 ms`; fused double-backward kernel remains future work). On a forward-only (non-autograd) 16K-parameter pair-force reference, `torch.compile` runs in `172.97 μs` at $B=1$ on AT-AT (`89.0K` steps/s at $B=256$), matching C++17 AVX2 IEEE-754 within $\le 7.80 \times 10^{-7}\,\text{Å}/\mathrm{fs}^2$ before classical chaotic Lyapunov divergence ($\tau_e = 21.7\text{–}26.4\,\mathrm{fs}$, so ps-scale NVE rollouts evaluate symplectic conservation and ensemble $h(r)$ structure rather than single-trajectory phase-space determinism).

### 3. Honest Scope Boundaries (Table 7)

Unitary norm locking is **necessary** for deep boundedness across $T \gg T_{\mathrm{train}}$, but **not sufficient** for contractive fixed-point convergence or thermodynamic stability when conservative gradients are absent:

| Stress Test | Regime | Cayley–Elsässer Result | Fair / Standard Baselines | Physical Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Single-depth SCF unrolling** | $T_{\mathrm{train}}=8 \to 16, 32, 64$ | F-MAE oscillates: Uracil `2.16 → 52.59 / 144.99 → 12.06`; Aspirin `2.68 → 43.06 / 84.01 → 15.93` | Pre-RMSNorm: Uracil `2.28 → 9.37 / 21.00 → 21.53`; Aspirin `3.04 → 7.45 / 11.76 → 13.02` | Unitary phase oscillation ($\lvert\lambda\rvert=1$) occurs without multi-depth training or contraction. |
| **3D conformer optimization** | $T_{\mathrm{train}}=16 \to 256$, RDKit MMFF94s (Aspirin) | **`81.7 ± 15.9%` bond valid** (`‖h₂₅₆‖/‖h₁₆‖ = 0.968 ± 0.011`), `0.0%` strict MMFF94s convergence ($\lvert\Delta E\rvert = 68.61$) | `0.0%` bond valid across Pre-RMSNorm, DyT, Derf (`15.99–17.15×`), and Looped EGNN (`1.15e6×`) | Norm locking prevents bond disintegration at $16\times$ depth, but does not descend into exact MMFF94s basins. |
| **Heavy-atom Mori–Zwanzig** | Non-conservative memory forces, 5,000 steps | Norm locked (`0.881 ± 0.024×` Ac-Ala3; `0.928 ± 0.014×` AT-AT), yet NVE heats (`1 ps KE_late = 5.99 / 2.37`; AT-AT `5 ps = 100%` expl) | Norm blowup `417.3–501.8×` and NVE heating (`1 ps KE_late = 2.51–35.84`) | Hidden-state norm stability cannot replace curl-free conservative forces $\mathbf{F} = -\nabla_{\mathbf{R}} E$. |

---

## Directory Structure

```text
cayley-elsasser-loop/
├── README.md
├── LICENSE                              # MIT + NO CLAUDE License (MITNC-1.0)
├── CITATION.cff                         # Machine-readable citation metadata (v2.0.0)
├── .gitignore
├── verify_repro.py                      # Standalone CPU end-to-end verification script
├── paper/
│   ├── Paper_v2.pdf                     # Compiled preprint PDF
│   ├── main.tex                         # Complete LaTeX source
│   ├── references_v2.bib                # BibTeX references
│   └── figures/                         # Vector PDF and raster PNG figures (fig1–fig4)
├── assets/
│   ├── preview_frame_mid.png            # Preview still of conservative SCF MD rollout
│   └── preview_5s.mp4                   # 5-second conservative SCF MD animation
├── checkpoints/
│   └── cand1_s42/                       # All 28 seed=42 conservative 39K checkpoints (4 molecules x 7 models)
├── code/
│   ├── physics/
│   │   ├── common_models.py             # Smooth C^3 RBFs, HarmonicCovEnergy0, Zero-LN Cayley-Elsasser MolBlock, EGNN, SchNet
│   │   ├── cand1_scf_potential.py       # Conservative weight-tied looped SCF potential (E = E_{0,cov} + E_theta, F = -grad_R E)
│   │   ├── cand2_mori_zwanzig.py        # Heavy-atom Mori-Zwanzig memory negative control (16-step BPTT)
│   │   ├── prep_cand3_mmff.py           # External RDKit MMFF94s conformer target preparation (ignoreInterfragInteractions=False)
│   │   ├── cand3_conformer_opt.py       # Coordinate-supervised 3D conformer optimizer diagnostic (T=16 -> T=256)
│   │   └── test_exp18_unit.py           # Automated FP64 unit-test, symmetry, conservation, and split-integrity suite
│   ├── recurrence/
│   │   ├── plasma_models/               # Pure Zero-LN Cayley-Elsasser loop block, fair baselines, and Zero-LN auditor
│   │   │   ├── __init__.py
│   │   │   ├── plasma_elsasser.py
│   │   │   ├── baselines.py
│   │   │   ├── protocol.py
│   │   │   └── triton_plasma_ops.py     # Optional CUDA Triton kernels with automatic PyTorch fallback
│   │   ├── tasks/                       # Synthetic Sudoku and non-Abelian S5 generators & evaluators
│   │   ├── minkowski_ops.py             # Negative Cl(1,2) multivector ablation module
│   │   ├── train_eval.py                # Shared optimizer, EMA, and deep-supervision training helpers
│   │   ├── models_exp15c.py             # 1M-tier mechanistic primitive ablation models
│   │   ├── run_exp15c.py                # 1,500-step Sudoku and 5,000-step S5 ablation trainer/evaluator
│   │   ├── summarize_exp15c.py          # Multi-seed (ddof=1) aggregator for mechanistic ablations
│   │   ├── models_exp16b.py             # Fair unit-RMS / res_scale=0.25 DyT, Derf, scoRNN-style, Pre-RMSNorm+Conv baselines
│   │   ├── run_exp16b.py                # Fair baseline trainer/evaluator (Sudoku & S5 with matched k=3 causal conv)
│   │   └── summarize_exp16b.py          # Multi-seed (ddof=1) aggregator for fair baselines
│   └── cpp/
│       └── bench_parity_avx2.cpp        # C++17 AVX2/FMA + OpenMP full-Verlet benchmark and numerical parity reference
└── results/
    ├── summary_cand1.json               # Conservative SCF static + 1.0 ps / 5.0 ps + pure-neural ablation summaries
    ├── summary_cand2.json               # Heavy-atom Mori-Zwanzig multi-seed summary
    ├── summary_cand3.json               # 3D conformer optimization & external RDKit MMFF94s summary
    ├── cand_f_v1_nocl_sudoku1500_s42.json   # Raw per-seed Sudoku 1,500-step logs for Cayley-Elsasser (No Cl(1,2))
    ├── cand_f_v1_nocl_sudoku1500_s123.json
    ├── cand_f_v1_nocl_sudoku1500_s7.json
    ├── exp15c_summary.json              # Mechanistic primitive ablation summary (Sudoku & S5)
    ├── exp16b_summary.json              # Fair unit-RMS / matched-conv baseline summary (Sudoku & S5)
    ├── polish_5k_summary.json           # 5,000-step S5 multi-seed ablation summary
    ├── latency_and_live_so3.json        # Kernel-fusion latency, C++/PyTorch parity, Lyapunov tau_e, and 33-ckpt live SO(3) audit
    └── exp18_independent_verification.json  # Independent 27,173-check verification ledger & Kabsch-corrected 5.0 ps recomputation
```

---

## Verified Software Environment

All experiments and verification checks were executed under the following software stack:

- **Python:** `3.12.13`
- **PyTorch:** `2.16.0+cu132` (CUDA `13.2`)
- **NumPy:** `2.5.5`
- **SciPy:** `1.18.1`
- **RDKit (for external MMFF94s conformer evaluation):** `2026.09.3`
- **C++ compiler (for AVX2 parity reference):** `g++` with `-O3 -std=c++17 -mavx2 -mfma -fopenmp`

GPU experiments used an NVIDIA RTX 3090 (24 GB VRAM) and CPU multi-threaded benchmarks used a 32-thread Intel i9-13900 AVX2 processor. `verify_repro.py` runs cleanly on CPU in FP64 without requiring a GPU.

---

## Building the Paper from LaTeX Source

```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

## Official External Molecular Datasets (MD17 and MD22)

Raw molecular trajectory `.npz` files are omitted from this repository to keep it compact and respect upstream distribution terms. Download the original contiguous DFT trajectories from the official dataset pages:

- **MD17 (Uracil, Aspirin):** `http://www.sgdml.org/#datasets` and `http://quantum-machine.org/gdml/#datasets`
  - `md17_uracil.npz` (133,770 frames, 12 atoms, $\Delta t = 0.5\,\mathrm{fs}$)
  - `md17_aspirin.npz` (211,762 frames, 21 atoms, $\Delta t = 0.5\,\mathrm{fs}$)
- **MD22 (Ac-Ala3-NHMe, AT-AT):** `http://www.sgdml.org/#datasets`
  - `md22_Ac-Ala3-NHMe.npz` (85,109 frames, 42 atoms, $\Delta t = 1.0\,\mathrm{fs}$)
  - `md22_AT-AT.npz` (20,001 frames, 60 atoms, $\Delta t = 1.0\,\mathrm{fs}$)

Place the four `.npz` files in a local folder (e.g., `./data/`) and point `MD_DATA_DIR=./data` before running any training or rollout script.

---

## Commands to Reproduce Every Benchmark

### 1. Automated Unit-Test, Symmetry, and Split-Integrity Suite (Table 10)

```bash
MD_DATA_DIR=./data python3 code/physics/test_exp18_unit.py
```

### 2. Mechanistic 1M-Tier Double Dissociation: Sudoku & Non-Abelian $S_5$ (Tables 1, 2, 11, 12)

```bash
# Pure Cayley-Elsasser (No Cl(1,2)) and primitive ablations (seeds 42, 123, 7)
cd code/recurrence
mkdir -p results_repro
for SEED in 42 123 7; do
  python3 run_exp15c.py --task sudoku --model cand_f_v1_nocl --tier 1M --seed $SEED \
    --steps 1500 --batch-size 128 --lr 2.4e-3 \
    --out results_repro/sudoku_cand_f_v1_nocl_s${SEED}.json
  python3 run_exp15c.py --task s5 --model cand_f_v1_nocl --tier 1M --seed $SEED \
    --steps 5000 --batch-size 256 --lr 3.0e-3 \
    --out results_repro/s5_cand_f_v1_nocl_s${SEED}.json
done

# Fair unit-RMS / res_scale=0.25 / matched k=3 conv baselines (Pre-RMSNorm+Conv, DyT, Derf, scoRNN-style)
for MODEL in b1_conv_rmsnorm dyt_zeroln_fixed_conv derf_zeroln_fixed_conv scornn_faithful_conv; do
  for SEED in 42 123 7; do
    python3 run_exp16b.py --task s5 --model $MODEL --seed $SEED \
      --steps 5000 --batch-size 256 --lr 3.0e-3 \
      --out results_repro/s5_${MODEL}_s${SEED}.json
  done
done
```

### 3. Conservative Weight-Tied Looped SCF Molecular Potentials (Tables 3, 4, 5, 6, 13, 14)

```bash
# Train & evaluate conservative 39K SCF potential + FP64 Velocity Verlet rollouts (1.0 ps and 5.0 ps)
MD_DATA_DIR=./data python3 code/physics/cand1_scf_potential.py \
  --molecule uracil --arch cayley_elsasser_scf --seed 42 --lr 3e-3 --steps 2000

# Pure-neural ablation without covalent prior (--no-layer0)
MD_DATA_DIR=./data python3 code/physics/cand1_scf_potential.py \
  --molecule uracil --arch cayley_elsasser_scf --seed 42 --lr 3e-3 --steps 2000 --no-layer0
```

Supported molecules: `uracil`, `aspirin`, `ac_ala3_nhme`, `at_at`.  
Supported architectures: `cayley_elsasser_scf`, `b1_rmsnorm_scf`, `dyt_scf`, `derf_scf`, `egnn_cons`, `schnet_cons`, `layer0_cov_only`.

### 4. Scope-Boundary Stress Tests: Mori–Zwanzig & Conformer Optimization (Tables 7, 15, 16)

```bash
# Heavy-atom Mori-Zwanzig negative control (unified 45 disjoint 16-step windows = 765 unique frames)
MD_DATA_DIR=./data python3 code/physics/cand2_mori_zwanzig.py \
  --molecule at_at --arch mz_cayley_elsasser --seed 42

# External RDKit MMFF94s conformer target prep (requires RDKit; ignoreInterfragInteractions=False)
# Writes targets to code/physics/data_cand3/ (omit --molecules to prepare all 4 molecules)
MD_DATA_DIR=./data python3 code/physics/prep_cand3_mmff.py --prep --molecules aspirin

# 3D conformer optimizer diagnostic (T_train=16 -> T_eval=16..256)
# Reads code/physics/data_cand3/ automatically (set RDKIT_PYTHON if RDKit lives in a separate env)
MD_DATA_DIR=./data python3 code/physics/cand3_conformer_opt.py \
  --mode train_eval --molecule aspirin --arch opt_cayley_elsasser --seed 42
```

### 5. C++ AVX2 Full-Verlet Reference Compilation (Table 9)

```bash
g++ -O3 -std=c++17 -mavx2 -mfma -fopenmp -o bench_parity_ieee code/cpp/bench_parity_avx2.cpp
g++ -O3 -ffast-math -std=c++17 -mavx2 -mfma -fopenmp -o bench_parity_fastmath code/cpp/bench_parity_avx2.cpp
```

---

## Citation

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{sheheade2026cayleyelsasser,
  title        = {Zero-LayerNorm Cayley--Els{\"a}sser Looped Networks: Causal Mechanism of Deep Recurrence and Conservative 3D Molecular Force Fields},
  author       = {Sheheade, Breveruos},
  year         = {2026},
  month        = dec,
  version      = {2.0.0},
  url          = {https://github.com/breveruos/cayley-elsasser-loop},
  note         = {Prior archival revision v1.2.0 DOI: 10.5281/zenodo.25453925; Concept DOI: 10.5281/zenodo.25399849}
}
```

---

## License

This repository—including source code, paper, trained checkpoints, results, and media—is released under the **MIT + NO CLAUDE License (`MITNC-1.0`)**, `SPDX-License-Identifier: LicenseRef-MITNC-1.0`. See [`LICENSE`](LICENSE) for the full text.
