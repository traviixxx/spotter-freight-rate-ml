"""Head-to-head comparison of the two branches' models on identical out-of-time rows.

Usage: python -I c02_compare.py <dir with p_orig.csv, p_ref.csv, p_refhgb.csv> <train_test.csv>
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/forecast-evaluation/scripts"))
import fstats as fs  # noqa: E402

pd.set_option("display.width", 220)
D, DATA = sys.argv[1], sys.argv[2]
raw = pd.read_csv(DATA)
raw["dt"] = pd.to_datetime(raw.date)
p = {k: pd.read_csv(f"{D}/p_{k}.csv") for k in ("orig", "ref", "refhgb")}
for k in p:
    p[k] = p[k].merge(raw[["load_id", "dt", "distance", "weight", "pickup", "delivery", "equipment"]], on="load_id")
base = p["orig"][["load_id", "split", "y", "dt", "distance", "weight", "pickup", "delivery", "equipment"]].copy()
for k in p:
    m = base.merge(p[k][["load_id", "split", "pred"]], on=["load_id", "split"], how="left", validate="one_to_one")
    assert m.pred.notna().all()
    base[k] = m.pred.values
cv = base[base.split.str.startswith("F")].copy()
st = base[base.split == "ST_unseen"].copy()
NAMES = {"orig": "f913a36 hybrid (main)", "ref": "refactor Ridge+TPS+EB (baseline)", "refhgb": "refactor + HGB residual"}

print("=" * 100)
print("1. PER-FOLD METRICS ON IDENTICAL ROWS")
rows = []
for k in NAMES:
    for f, g in cv.groupby("split"):
        m = fs.point_metrics(g.y, g[k])
        rows.append({"model": NAMES[k], "fold": f, "n": m["n"], "RMSE": m["rmse"], "MAE": m["mae"], "bias_pct": m["bias_pct"],
                     "score": m["score"], "MAPE": m["mape_pct"], "within5": 100 * m["within_0.05"]})
t = pd.DataFrame(rows)
for metric in ("RMSE", "MAE", "bias_pct", "score", "within5"):
    print(f"\n{metric}:")
    pv = t.pivot(index="model", columns="fold", values=metric)
    pv["mean_of_folds"] = pv.mean(axis=1)
    print(pv.round(3).to_string())
print("\npooled over 4 folds (how the refactor report aggregates):")
for k in NAMES:
    m = fs.point_metrics(cv.y, cv[k])
    print(f"   {NAMES[k]:34s} RMSE={m['rmse']:.2f} MAE={m['mae']:.2f} score={m['score']:.3f} MAPE={m['mape_pct']:.3f}% bias={m['bias_pct']:+.3f}% within5={100 * m['within_0.05']:.2f}%")

print("\n" + "=" * 100)
print("2. PAIRED DAY-BLOCK BOOTSTRAP (one weight per day shared across overlapping folds): refactor minus f913a36")
for stat in ("mae", "rmse", "score"):
    r = fs.paired_block_bootstrap(cv.dt, cv.y, cv.orig, cv.ref, stat, folds=cv.split)
    print(f"   all folds   {stat:5s} diff={r['point']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]  P(refactor larger)={r['p_diff_gt_0']:.3f}")
late = cv[cv.split != "F1"]
for stat in ("mae", "rmse", "score"):
    r = fs.paired_block_bootstrap(late.dt, late.y, late.orig, late.ref, stat, folds=late.split)
    print(f"   F2-F4 only  {stat:5s} diff={r['point']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]  P(refactor larger)={r['p_diff_gt_0']:.3f}")
f1 = cv[cv.split == "F1"]
for stat in ("mae", "rmse"):
    r = fs.paired_block_bootstrap(f1.dt, f1.y, f1.orig, f1.ref, stat)
    print(f"   F1 only     {stat:5s} diff={r['point']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")
r = fs.paired_block_bootstrap(cv.dt, cv.y, cv.ref, cv.refhgb, "mae", folds=cv.split)
print(f"   refactor+HGB minus refactor, MAE: {r['point']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")
r = fs.paired_block_bootstrap(f1.dt, f1.y, f1.ref, f1.refhgb, "rmse")
print(f"   refactor+HGB minus refactor, F1 RMSE: {r['point']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")
da = (cv.orig - cv.y).abs().groupby(cv.dt).mean()
db = (cv.ref - cv.y).abs().groupby(cv.dt).mean()
f4 = cv[cv.split == "F4"]
print("   DM-HLN on F4 daily MAE (61 non-overlapping days):",
      {k: round(v, 4) for k, v in fs.dm_test((f4.orig - f4.y).abs().groupby(f4.dt).mean().values, (f4.ref - f4.y).abs().groupby(f4.dt).mean().values).items()})

print("\n" + "=" * 100)
print("3. WHERE DO THEY DIFFER? F1 by distance and by week; bias by horizon (all folds)")
cv["dist_bucket"] = pd.cut(cv.distance, [0, 150, 300, 600, 1200, 2000, 4000])
for name, g in (("F1", cv[cv.split == "F1"]), ("F2-F4", late.assign(dist_bucket=pd.cut(late.distance, [0, 150, 300, 600, 1200, 2000, 4000])))):
    seg = g.groupby("dist_bucket", observed=True).apply(lambda x: pd.Series({
        "n": len(x), "MAPE_orig": 100 * np.mean(np.abs(x.orig / x.y - 1)), "MAPE_ref": 100 * np.mean(np.abs(x.ref / x.y - 1)),
        "bias_orig": 100 * np.mean(x.orig / x.y - 1), "bias_ref": 100 * np.mean(x.ref / x.y - 1)}), include_groups=False)
    print(f"\n[{name}] by distance:")
    print(seg.round(3).to_string())
for k in ("orig", "ref"):
    hb = []
    for f, g in cv.groupby("split"):
        cut = {"F1": "2025-04-30", "F2": "2025-06-30", "F3": "2025-07-31", "F4": "2025-08-31"}[f]
        hb.append(fs.horizon_bias(g.dt, g.y, g[k], cut).bias_pct.rename(f))
    hb = pd.concat(hb, axis=1)
    hb["mean"] = hb.mean(axis=1)
    print(f"\nbias % by week since cutoff, {NAMES[k]}:")
    print(hb.round(2).T.to_string())

print("\n" + "=" * 100)
print("4. SEGMENTS (all folds pooled)")
cv["weight_status"] = np.where(cv.weight.isna(), "missing", np.where(cv.weight < 0, "negative", "normal"))
cv["lane"] = cv.pickup + ">" + cv.delivery
for col in ("weight_status", "equipment"):
    seg = cv.groupby(col).apply(lambda x: pd.Series({"n": len(x), "MAPE_orig": 100 * np.mean(np.abs(x.orig / x.y - 1)),
                                                     "MAPE_ref": 100 * np.mean(np.abs(x.ref / x.y - 1))}), include_groups=False)
    print(seg.round(3).to_string())

print("\n" + "=" * 100)
print("5. UNSEEN CITIES (train <= Aug 31 without 8 cities, score Sep-Oct loads touching them)")
for k in NAMES:
    m = fs.point_metrics(st.y, st[k])
    print(f"   {NAMES[k]:34s} n={m['n']} RMSE={m['rmse']:.2f} MAE={m['mae']:.2f} MAPE={m['mape_pct']:.3f}% bias={m['bias_pct']:+.3f}%")
r = fs.paired_block_bootstrap(st.dt, st.y, st.orig, st.ref, "mae")
print(f"   refactor minus f913a36 MAE: {r['point']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")
