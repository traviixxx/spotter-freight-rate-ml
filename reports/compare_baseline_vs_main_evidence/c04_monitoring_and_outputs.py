"""Monitoring design, validation outputs and guardrail sensitivity: f913a36 (main) vs 7752f48 (baseline).

Usage: python -I c04_monitoring_and_outputs.py <cmp dir> <snapshot f913a36> <snapshot 7752f48> <train_test.csv> <validation.csv>
Needs p_orig.csv / p_ref.csv from c01 and s_orig_val.csv / s_ref_val.csv from c03 in <cmp dir>.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.expanduser("~/.claude/skills/forecast-evaluation/scripts"))
sys.path.insert(0, os.path.expanduser("~/.claude/skills/forecast-decision/scripts"))
import decide as dc  # noqa: E402
import fstats as fs  # noqa: E402

C, SNAP_O, SNAP_R, TRAIN, VAL = sys.argv[1:6]
pd.set_option("display.width", 200)
raw = pd.read_csv(TRAIN)
raw["dt"] = pd.to_datetime(raw.date)
pr = pd.read_csv(f"{C}/p_ref.csv").merge(raw[["load_id", "dt"]], on="load_id")
po = pd.read_csv(f"{C}/p_orig.csv").merge(raw[["load_id", "dt"]], on="load_id")
f4r, f4o = pr[pr.split == "F4"], po[po.split == "F4"]

print("=== 1. WAPE-95 alert sensitivity on F4")
for name, g in (("refactor", f4r), ("f913a36", f4o)):
    s = fs.shift_sensitivity(g.y, g.pred)
    print(f"   {name:9s} base score {s['base_score']:.3f}: alert needs +{100 * s['over_forecast_shift_to_alert']:.1f}% / "
          f"-{100 * s['under_forecast_shift_to_alert']:.1f}%  (book ${s['book_value']:,.0f})")

print("=== 2. CUSUM as configured in the refactor (sigma from the monitored series, k=0.5, h=4.5)")
daily = np.log(f4r.pred / f4r.y).groupby(f4r.dt).mean()
cs = fs.cusum(daily, sigma=daily.std(ddof=1), k=0.5, h=4.5)
print(f"   daily sigma={daily.std(ddof=1) * 100:.3f}%  k in log units={0.5 * daily.std(ddof=1) * 100:.3f}%  "
      f"alarm days={int(cs.alarm.sum())}/61  first={cs.index[cs.alarm.values.argmax()].date()}")
print(f"   mean daily bias on alarm days={100 * daily[cs.alarm.values].mean():+.3f}%  on other days={100 * daily[~cs.alarm.values].mean():+.3f}%")
f2 = pr[pr.split == "F2"]
d2 = np.log(f2.pred / f2.y).groupby(f2.dt).mean()
sig2 = (d2 - d2.mean()).std(ddof=1)
for delta in (0.005, 0.01):
    k = (delta / 2) / sig2
    for nm, ser in (("F2 (in-control reference, centred)", d2 - d2.mean()), ("F4 as is", daily)):
        c = fs.cusum(ser, sigma=sig2, k=k, h=4.5)
        print(f"   delta={delta * 100:.1f}% (k={k:.2f} sigma, sigma_ref={sig2 * 100:.3f}%): {nm:36s} alarm days={int(c.alarm.sum())}/{len(c)}")

print("=== 3. Validation predictions (Nov-Dec, 12,000 loads): refactor vs f913a36")
va = pd.read_csv(VAL)
m = va.merge(pd.read_csv(f"{C}/s_orig_val.csv").rename(columns={"pred": "orig"}), on="load_id") \
      .merge(pd.read_csv(f"{C}/s_ref_val.csv").rename(columns={"pred": "ref"}), on="load_id")
r = m.ref / m.orig - 1
print(f"   corr={np.corrcoef(m.ref, m.orig)[0, 1]:.5f}  ratio mean={100 * r.mean():+.3f}%  |ratio| P50={100 * r.abs().median():.2f}% "
      f"P95={100 * r.abs().quantile(.95):.2f}% max={100 * r.abs().max():.2f}%")
print(f"   book total: orig ${m.orig.sum():,.0f}  refactor ${m.ref.sum():,.0f}  ({100 * (m.ref.sum() / m.orig.sum() - 1):+.3f}%)")
big = m.assign(r=r).loc[r.abs().nlargest(6).index, ["load_id", "pickup", "delivery", "distance", "equipment", "date", "orig", "ref", "r"]]
print(big.round(3).to_string(index=False))

print("=== 4. Envelope guardrail with +/-10% distance neighbourhoods (decide.envelope_flags)")
tr = raw.assign(rpm=raw.posted_rate / raw.distance)
tr = tr[(tr.rpm > 1.3) & (tr.rpm < 3.8)]
for nm, col in (("f913a36", "orig"), ("refactor", "ref")):
    nv = m.assign(prpm=m[col] / m.distance)
    f = dc.envelope_flags(tr, nv, "rpm", "prpm", ["equipment"], "distance")
    flagged = nv.loc[f.index[f.flag == "above envelope"], "date"]
    print(f"   {nm:9s}", f.flag.replace("", "ok").value_counts().to_dict(),
          f"| above-envelope dates {flagged.min()}..{flagged.max()}" if len(flagged) else "")

print("=== 5. December chart")
dec_o = pd.read_csv(f"{SNAP_O}/data/december_chart_inputs.csv")
dec_r = pd.read_csv(f"{SNAP_R}/data/december_chart_inputs.csv")
dd = dec_o[["date", "predicted_rate"]].merge(dec_r[["date", "predicted_rate"]], on="date", suffixes=("_orig", "_ref"))
dd["diff_pct"] = 100 * (dd.predicted_rate_ref / dd.predicted_rate_orig - 1)
print(f"   orig ${dd.predicted_rate_orig.min():.2f}-{dd.predicted_rate_orig.max():.2f}, refactor ${dd.predicted_rate_ref.min():.2f}-"
      f"{dd.predicted_rate_ref.max():.2f}; diff mean {dd.diff_pct.mean():+.2f}% range {dd.diff_pct.min():+.2f}..{dd.diff_pct.max():+.2f}%; "
      f"shape corr {np.corrcoef(dd.predicted_rate_orig, dd.predicted_rate_ref)[0, 1]:.3f}")
mt = json.load(open(f"{SNAP_R}/reports/validation_metrics.json"))
print("=== 6. refactor hyperparameters per fold:", mt["rolling_origin_cv"]["prod_hyperparams_per_fold"])
