#!/usr/bin/env python3
import glob, json, math
from pathlib import Path
import numpy as np

ORDER = [
    "b1_rmsnorm", "dyt_zeroln", "derf_zeroln", "scornn_cayley_linear",
    "only_cl12_wext", "only_elsasser", "only_cayley_su2",
    "no_elsasser_cayley_plus_cl12", "full_cand_f",
]
RES = Path(__file__).resolve().parent / "results"

def agg_vals(vals):
    v = [x for x in vals if x is not None and math.isfinite(x)]
    if not v:
        return {"mean": None, "std": None, "vals": vals, "n_ok": 0}
    a = np.array(v, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 4),
        "std": round(float(a.std(ddof=1)) if len(a) > 1 else 0.0, 4),
        "vals": [round(float(x), 4) if x is not None else None for x in vals],
        "n_ok": len(v),
    }

def fmt_pct(a):
    if a["mean"] is None:
        return "   DIV     "
    return f"{100*a["mean"]:5.1f}±{100*a["std"]:4.1f}%"

def fmt_nr(a):
    if a["mean"] is None:
        return "    NaN      "
    return f"{a["mean"]:6.3f}±{a["std"]:5.3f}"

def main():
    summary = {"sudoku": {}, "s5": {}}
    sud_files = sorted(glob.glob(str(RES / "sudoku" / "*.json")))
    if sud_files:
        rows = {}
        for p in sud_files:
            d = json.load(open(p))
            rows.setdefault(d["name"], []).append(d)
        print("=== SUDOKU 1M (1500x128 @ lr=0.0024, T=16/64/128/256, n=3) ===")
        for nm in ORDER:
            if nm not in rows: continue
            rs = sorted(rows[nm], key=lambda x: x["seed"])
            divs = sum(1 for r in rs if r["diverged"])
            pc = rs[0]["p_core"]
            def get_m(sp, t, k):
                return agg_vals([None if r["diverged"] else r["eval"]["grid"][f"{sp}_T{t}"][k] for r in rs])
            nr = agg_vals([r["eval"].get("norm_ratio_256_16") for r in rs])
            nan_cnt = sum(1 for r in rs if r["diverged"] or r["eval"].get("any_nan_T256"))
            entry = {
                "p_core": pc, "p_total": rs[0]["p_total"], "zero_ln_passed": all(r["zero_ln_passed"] for r in rs),
                "n": len(rs), "diverged_count": divs, "nan_T256_count": nan_cnt,
                "norm_ratio_256_16": nr,
                "norm_ratio_64_16": agg_vals([r["eval"].get("norm_ratio_64_16") for r in rs]),
                "norm_ratio_128_16": agg_vals([r["eval"].get("norm_ratio_128_16") for r in rs]),
            }
            for sp in ("test_id", "ood_hard", "ood_extreme"):
                for t in (16, 64, 128, 256):
                    for k in ("board_em", "blank_acc", "cell_acc", "valid_rate"):
                        entry[f"{sp}_T{t}_{k}"] = get_m(sp, t, k)
            summary["sudoku"][nm] = entry
            print(f"{nm:29s} P={pc:7,d} div={divs}/{len(rs)} | "
                  f"ID16={fmt_pct(entry["test_id_T16_board_em"])} "
                  f"ID64={fmt_pct(entry["test_id_T64_board_em"])} "
                  f"ID128={fmt_pct(entry["test_id_T128_board_em"])} "
                  f"ID256={fmt_pct(entry["test_id_T256_board_em"])} | "
                  f"H256={fmt_pct(entry["ood_hard_T256_board_em"])} | "
                  f"E256={fmt_pct(entry["ood_extreme_T256_board_em"])} | "
                  f"nr={fmt_nr(nr)}")

    s5_files = sorted(glob.glob(str(RES / "s5" / "*.json")))
    if s5_files:
        rows = {}
        for p in s5_files:
            d = json.load(open(p))
            rows.setdefault(d["name"], []).append(d)
        print("\n=== S_5 1M (2000x256 @ lr=0.0030, L=16/24/32/48, T=16..128, n=3) ===")
        for nm in ORDER:
            if nm not in rows: continue
            rs = sorted(rows[nm], key=lambda x: x["seed"])
            divs = sum(1 for r in rs if r["diverged"])
            pc = rs[0]["p_core"]
            def get_m(lbl, k):
                return agg_vals([None if r["diverged"] else r["eval"]["grid"][lbl][k] for r in rs])
            nr128 = agg_vals([r["eval"].get("norm_ratio_128_16") for r in rs])
            nr64 = agg_vals([r["eval"].get("norm_ratio_64_16") for r in rs])
            nan_cnt = sum(1 for r in rs if r["diverged"] or r["eval"].get("any_nan_T128"))
            entry = {
                "p_core": pc, "p_total": rs[0]["p_total"], "zero_ln_passed": all(r["zero_ln_passed"] for r in rs),
                "n": len(rs), "diverged_count": divs, "nan_T128_count": nan_cnt,
                "norm_ratio_128_16": nr128, "norm_ratio_64_16": nr64,
            }
            for lbl in ("ID_L16_T16", "ID_L16_T32", "ID_L16_T64", "OOD_L24_T64", "OOD_L32_T64", "OOD_L32_T128", "OOD_L48_T64", "OOD_L48_T128"):
                for k in ("acc_final", "acc_all", "seq_em"):
                    entry[f"{lbl}_{k}"] = get_m(lbl, k)
            summary["s5"][nm] = entry
            print(f"{nm:29s} P={pc:7,d} div={divs}/{len(rs)} | "
                  f"L16_16={fmt_pct(entry["ID_L16_T16_acc_all"])} "
                  f"L16_64={fmt_pct(entry["ID_L16_T64_acc_all"])} "
                  f"L16_fin64={fmt_pct(entry["ID_L16_T64_acc_final"])} | "
                  f"L32_128={fmt_pct(entry["OOD_L32_T128_acc_all"])} "
                  f"L48_128={fmt_pct(entry["OOD_L48_T128_acc_all"])} | "
                  f"nr128={fmt_nr(nr128)}")

    out_p = Path(__file__).resolve().parent / "summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_p}")

if __name__ == "__main__":
    main()
