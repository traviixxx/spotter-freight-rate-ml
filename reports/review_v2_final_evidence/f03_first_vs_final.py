"""First version (f913a36 hybrid) versus the published v2 (7cbf321) on identical out-of-time rows.

Step 1 shows the published model is the model benchmarked in Spotter_AI_Compare_baseline_vs_main.md
(per-row identity of the out-of-time predictions), so step 2 is a like-for-like comparison of the two
versions the user asked about. Predictions were dumped with compare_baseline_vs_main_evidence/c01_dump_predictions.py
run inside a `git archive` of each commit.

Usage: python -I f03_first_vs_final.py <export of 7cbf321> <p_first.csv> <p_final.csv> <p_refactor_15c385e.csv>
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

ROOT, P_FIRST, P_FINAL, P_REF = sys.argv[1:5]
sys.path.insert(0, ROOT)
from src import fstats as fs  # noqa: E402

pd.set_option("display.width", 220)
first, final, ref = (pd.read_csv(p) for p in (P_FIRST, P_FINAL, P_REF))
key = ["load_id", "split"]
m = final.merge(ref, on=key, suffixes=("", "_ref"), validate="one_to_one")
print("=" * 100)
print("1. IS THE PUBLISHED MODEL THE ONE BENCHMARKED BEFORE?")
print(f"   rows {len(final)} vs {len(ref)}; matched {len(m)}; max |published - 15c385e| = {np.abs(m.pred - m.pred_ref).max():.2e} USD")

raw = pd.read_csv(f"{ROOT}/data/train_test.csv")
raw["dt"] = pd.to_datetime(raw.date)
t = first.merge(final, on=key, suffixes=("_first", "_final"), validate="one_to_one").merge(raw[["load_id", "dt"]], on="load_id")
assert np.allclose(t.y_first, t.y_final)
t["y"] = t.y_first
cv, st = t[t.split.str.startswith("F")], t[t.split == "ST_unseen"]

print("\n" + "=" * 100)
print("2. PER-FOLD METRICS, IDENTICAL ROWS (4 expanding folds; F1 trains on 4 months, F4 on 8)")
rows = []
for f, g in cv.groupby("split"):
    a, b = fs.point_metrics(g.y, g.pred_first), fs.point_metrics(g.y, g.pred_final)
    rows.append({"fold": f, "n": a["n"], "first RMSE": a["rmse"], "final RMSE": b["rmse"], "first MAE": a["mae"], "final MAE": b["mae"],
                 "first MAPE%": a["mape_pct"], "final MAPE%": b["mape_pct"], "first bias%": a["bias_pct"], "final bias%": b["bias_pct"],
                 "first within5%": 100 * a["within_0.05"], "final within5%": 100 * b["within_0.05"]})
print(pd.DataFrame(rows).set_index("fold").round(2).to_string())

print("\n" + "=" * 100)
print("3. PAIRED DAY-BLOCK BOOTSTRAP OF MAE(final) - MAE(first), USD/load (negative = final better)")
for label, g, folds in (("all four folds", cv, cv.split), ("F2-F4 (>= 6 months of training)", cv[cv.split != "F1"], cv[cv.split != "F1"].split),
                        ("F1 only (4 months of training)", cv[cv.split == "F1"], None), ("8 unseen cities (spatio-temporal holdout)", st, None)):
    r = fs.paired_block_bootstrap(g.dt, g.y, g.pred_first, g.pred_final, "mae", folds=folds)
    print(f"   {label:42s} {r['point']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]  ({r['n_blocks']} day blocks, n={len(g)})")
g = cv[cv.split == "F4"]
daily = g.assign(a=(g.y - g.pred_first).abs(), b=(g.y - g.pred_final).abs()).groupby("dt")[["a", "b"]].mean().sort_index()
d = fs.dm_test(daily.a, daily.b)
print("   Diebold-Mariano (HLN) on F4 daily mean absolute error, first vs final: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items()))
