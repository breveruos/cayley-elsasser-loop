#!/usr/bin/env python3
"""Aggregate exp16b_arch_truth results + compare cleanly against exp15c reference."""
import json, math
from pathlib import Path
import statistics

BASE = Path(__file__).resolve().parent
RES = BASE / "results"
EXP15C_SUM = BASE.parent / "exp15c_arch_ablate" / "summary.json"


def _stats(vals):
    v = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    if not v:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": round(float(statistics.fmean(v)), 5),
        "std": round(float(statistics.stdev(v)), 5) if len(v) > 1 else 0.0,
        "min": round(float(min(v)), 5),
        "max": round(float(max(v)), 5),
        "n": len(v),
    }


def load_group(subdir: Path):
    rows = []
    if not subdir.exists():
        return rows
    for p in sorted(subdir.glob("*.json")):
        rows.append(json.loads(p.read_text()))
    return rows


def agg_sudoku(rows):
    by_key = {}
    for r in rows:
        k = f"{r['name']}__lr{r['lr']}"
        by_key.setdefault(k, []).append(r)
    out = {}
    for k, rs in sorted(by_key.items()):
        ok = [r for r in rs if not r["diverged"]]
        splits = [
            "test_id_T16", "test_id_T64", "test_id_T128", "test_id_T256",
            "ood_hard_T16", "ood_hard_T64", "ood_hard_T128", "ood_hard_T256",
            "ood_extreme_T16", "ood_extreme_T64", "ood_extreme_T128", "ood_extreme_T256",
        ]
        metrics = {}
        for sp in splits:
            metrics[sp] = {
                m: _stats([r["eval"]["grid"][sp][m] for r in ok if sp in r["eval"]["grid"]])
                for m in ("board_em", "valid_rate", "blank_acc", "cell_acc", "nan_frac")
            }
        out[k] = {
            "name": rs[0]["name"],
            "lr": rs[0]["lr"],
            "p_core": rs[0]["p_core"],
            "p_total": rs[0]["p_total"],
            "zero_ln_passed": all(r["zero_ln_passed"] for r in rs),
            "skew_vec_group": rs[0].get("optimizer_config", {}).get("skew_vec_group"),
            "n_total": len(rs),
            "n_diverged": sum(1 for r in rs if r["diverged"]),
            "n_nan_T256": sum(1 for r in rs if r["eval"].get("any_nan_T256")),
            "seeds": [r["seed"] for r in rs],
            "norm_ratio_64_16": _stats([r["eval"].get("norm_ratio_64_16") for r in ok]),
            "norm_ratio_128_16": _stats([r["eval"].get("norm_ratio_128_16") for r in ok]),
            "norm_ratio_256_16": _stats([r["eval"].get("norm_ratio_256_16") for r in ok]),
            "train_wall_s": _stats([r["train_wall_s"] for r in rs]),
            "grid": metrics,
            "per_seed": [
                {
                    "seed": r["seed"],
                    "diverged": r["diverged"],
                    "nan_step": r["nan_step"],
                    "train_wall_s": r["train_wall_s"],
                    "final_loss_ema": r["final_loss_ema"],
                    "selected_weights": r["selected_weights"],
                    "norm_ratio_64_16": r["eval"].get("norm_ratio_64_16"),
                    "norm_ratio_128_16": r["eval"].get("norm_ratio_128_16"),
                    "norm_ratio_256_16": r["eval"].get("norm_ratio_256_16"),
                    "any_nan_T256": r["eval"].get("any_nan_T256"),
                    "ID_T16_em": r["eval"]["grid"].get("test_id_T16", {}).get("board_em"),
                    "ID_T64_em": r["eval"]["grid"].get("test_id_T64", {}).get("board_em"),
                    "ID_T128_em": r["eval"]["grid"].get("test_id_T128", {}).get("board_em"),
                    "ID_T256_em": r["eval"]["grid"].get("test_id_T256", {}).get("board_em"),
                    "Hard_T16_em": r["eval"]["grid"].get("ood_hard_T16", {}).get("board_em"),
                    "Hard_T256_em": r["eval"]["grid"].get("ood_hard_T256", {}).get("board_em"),
                    "Ext_T256_em": r["eval"]["grid"].get("ood_extreme_T256", {}).get("board_em"),
                    "diagnostics": r.get("diagnostics", {}),
                }
                for r in sorted(rs, key=lambda x: x["seed"])
            ],
        }
    return out


def agg_s5(rows):
    by_key = {}
    for r in rows:
        by_key.setdefault(r["name"], []).append(r)
    out = {}
    pairs = [
        "ID_L16_T16", "ID_L16_T32", "ID_L16_T64",
        "OOD_L24_T64", "OOD_L32_T64", "OOD_L32_T128",
        "OOD_L48_T64", "OOD_L48_T128",
    ]
    for name, rs in sorted(by_key.items()):
        ok = [r for r in rs if not r["diverged"]]
        metrics = {}
        for sp in pairs:
            metrics[sp] = {
                m: _stats([r["eval"]["grid"][sp][m] for r in ok if sp in r["eval"]["grid"]])
                for m in ("acc_all", "acc_final", "seq_em", "nan_frac")
            }
        out[name] = {
            "name": name,
            "steps": rs[0]["steps"],
            "lr": rs[0]["lr"],
            "p_core": rs[0]["p_core"],
            "p_total": rs[0]["p_total"],
            "zero_ln_passed": all(r["zero_ln_passed"] for r in rs),
            "skew_vec_group": rs[0].get("optimizer_config", {}).get("skew_vec_group"),
            "n_total": len(rs),
            "n_diverged": sum(1 for r in rs if r["diverged"]),
            "n_nan_T128": sum(1 for r in rs if r["eval"].get("any_nan_T128")),
            "seeds": [r["seed"] for r in rs],
            "norm_ratio_64_16": _stats([r["eval"].get("norm_ratio_64_16") for r in ok]),
            "norm_ratio_128_16": _stats([r["eval"].get("norm_ratio_128_16") for r in ok]),
            "train_wall_s": _stats([r["train_wall_s"] for r in rs]),
            "grid": metrics,
            "per_seed": [
                {
                    "seed": r["seed"],
                    "diverged": r["diverged"],
                    "nan_step": r["nan_step"],
                    "train_wall_s": r["train_wall_s"],
                    "final_loss_ema": r["final_loss_ema"],
                    "selected_weights": r["selected_weights"],
                    "norm_ratio_64_16": r["eval"].get("norm_ratio_64_16"),
                    "norm_ratio_128_16": r["eval"].get("norm_ratio_128_16"),
                    "any_nan_T128": r["eval"].get("any_nan_T128"),
                    "L16_T16_all": r["eval"]["grid"].get("ID_L16_T16", {}).get("acc_all"),
                    "L16_T64_all": r["eval"]["grid"].get("ID_L16_T64", {}).get("acc_all"),
                    "L16_T64_fin": r["eval"]["grid"].get("ID_L16_T64", {}).get("acc_final"),
                    "L16_T64_em": r["eval"]["grid"].get("ID_L16_T64", {}).get("seq_em"),
                    "L24_T64_all": r["eval"]["grid"].get("OOD_L24_T64", {}).get("acc_all"),
                    "L32_T64_all": r["eval"]["grid"].get("OOD_L32_T64", {}).get("acc_all"),
                    "L32_T128_all": r["eval"]["grid"].get("OOD_L32_T128", {}).get("acc_all"),
                    "L48_T64_all": r["eval"]["grid"].get("OOD_L48_T64", {}).get("acc_all"),
                    "L48_T128_all": r["eval"]["grid"].get("OOD_L48_T128", {}).get("acc_all"),
                    "diagnostics": r.get("diagnostics", {}),
                }
                for r in sorted(rs, key=lambda x: x["seed"])
            ],
        }
    return out


def main():
    sud = agg_sudoku(load_group(RES / "sudoku"))
    s5_2k = agg_s5(load_group(RES / "s5_2k"))
    s5_5k = agg_s5(load_group(RES / "s5_5k"))
    exp15c_ref = {}
    if EXP15C_SUM.exists():
        d = json.loads(EXP15C_SUM.read_text())
        exp15c_ref = {"sudoku": d.get("sudoku", {}), "s5": d.get("s5", {})}
    out = {"sudoku": sud, "s5_2k": s5_2k, "s5_5k": s5_5k, "exp15c_ref_keys": {
        "sudoku": list(exp15c_ref.get("sudoku", {}).keys()),
        "s5": list(exp15c_ref.get("s5", {}).keys()),
    }}
    (BASE / "summary.json").write_text(json.dumps(out, indent=2))
    print("WROTE summary.json | sudoku keys:", list(sud.keys()), "| s5_2k:", list(s5_2k.keys()), "| s5_5k:", list(s5_5k.keys()))


if __name__ == "__main__":
    main()
