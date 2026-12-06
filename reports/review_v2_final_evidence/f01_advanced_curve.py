"""The v2 'Advanced' curve re-runs the model for the same load on every day of Nov-Dec, changing only
the date and keeping the load's own market_index, and draws the 90% band of the load's tier on each day.
Two questions: (1) does the curve equal the submitted forecast on the service date, (2) is the 90% band
still a 90% band on the other days, where the index of that day is not the one stored on the load?

(2) is answered on labelled data: model fitted <= 2025-08-31, Sep-Oct loads scored with the daily index
of k days earlier in place of their own (what a curve point k days away from the service date uses).

Usage: python -I f01_advanced_curve.py <snapshot of the published v2 commit>
"""
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

ROOT = sys.argv[1]
sys.path.insert(0, ROOT)
warnings.simplefilter("ignore")
from src.model import FreightRateModel  # noqa: E402

val = pd.read_csv(f"{ROOT}/data/validation.csv")
manifest = json.load(open(f"{ROOT}/models/freight_rate_model.manifest.json"))
q = manifest["conformal_q_by_tier"]
model = joblib.load(f"{ROOT}/models/freight_rate_model.joblib")
t = open(f"{ROOT}/reports/sales_reference.js").read()
ref = json.loads(t[t.index("{"):t.rindex("}") + 1])
dates = ref["dates"]
loads = pd.DataFrame(ref["loads"], columns=["load_id", "pickup", "delivery", "equipment", "weight", "date", "forecast", "tier", "lo", "hi", "curve"])

print("=" * 100)
print("1. THE ANCHOR ON THE SERVICE DATE")
sub = pd.read_csv(f"{ROOT}/validation_predictions.csv").set_index("load_id").predicted_rate
on_day = np.array([c[dates.index(d)] for c, d in zip(loads.curve, loads.date)]) / 100
print(f"   curve value on the service date == submitted predicted_rate for {int((np.round(on_day, 2) == sub.loc[loads.load_id].values).sum())}/{len(loads)} loads")
print(f"   loads with an Advanced price: {int(loads.forecast.notna().sum())}/{len(loads)}; with a lane P50: {sum('|'.join(k) in ref['book'] for k in zip(loads.pickup, loads.delivery, loads.equipment))}")
curve = np.array(loads.curve.tolist()) / 100
print(f"   within one load, curve max/min over the 61 days: median {100 * np.median(curve.max(1) / curve.min(1) - 1):.1f}%, P90 {100 * np.quantile(curve.max(1) / curve.min(1) - 1, .9):.1f}%")

print("\n" + "=" * 100)
print("2. MODEL-INTERNAL CHECK ON NOV-DEC: curve point (own index kept) versus the model's forecast with that day's index")
daily = val.groupby("date").market_index.mean()
rng = np.random.default_rng(0)
pick = val[val.market_index.notna()].sample(400, random_state=0)
rows = []
for d in dates[::3]:
    kept = model.predict(pick.assign(date=d), strict=False)
    with_day = model.predict(pick.assign(date=d, market_index=daily[d]), strict=False)
    gap = np.abs(np.log(with_day / kept))
    tier_q = np.array([q["unseen_city" if (r.pickup not in model.featurizer_.seen_cities_ or r.delivery not in model.featurizer_.seen_cities_) else "standard"] for r in pick.itertuples()])
    rows.append(pd.DataFrame({"days_from_service": (pd.Timestamp(d) - pd.to_datetime(pick.date)).dt.days.abs().values, "gap": gap, "outside": gap > tier_q,
                              "same_weekday": (pd.Timestamp(d).dayofweek == pd.to_datetime(pick.date).dt.dayofweek).values}))
g = pd.concat(rows)
g = g[g.days_from_service > 0]
print(f"   {len(g)} (load, other day) pairs: median |gap| {100 * (np.exp(g.gap.median()) - 1):.2f}%, P90 {100 * (np.exp(g.gap.quantile(.9)) - 1):.2f}%; "
      f"model's own day-specific forecast falls outside the drawn 90% band in {100 * g.outside.mean():.1f}% of pairs")
print(f"   same weekday as the service date: outside {100 * g[g.same_weekday].outside.mean():.1f}% | different weekday: outside {100 * g[~g.same_weekday].outside.mean():.1f}%")

print("\n" + "=" * 100)
print("3. LABELLED CHECK (model fitted <= 2025-08-31, Sep-Oct clean loads): band coverage when the index is k days old")
df = pd.read_csv(f"{ROOT}/data/train_test.csv")
df["dt"] = pd.to_datetime(df.date)
rpm = df.posted_rate / df.distance
m = FreightRateModel().fit(df[df.dt <= "2025-08-31"].drop(columns="dt"))
te = df[(df.dt >= "2025-09-01") & (rpm > 1.3) & (rpm < 3.8) & df.market_index.notna() & df.weight.notna()].copy()
day_idx = df.groupby("dt").market_index.mean()
y = te.posted_rate.to_numpy()
print(f"   n={len(te)}, deployed q(standard)={q['standard']} -> band +/-{100 * (np.exp(q['standard']) - 1):.2f}%")
p = m.predict(te.drop(columns="dt"), strict=False)
print(f"   own index (what the service-date point uses): coverage {100 * np.mean(np.abs(np.log(p / y)) <= q['standard']):.1f}%  MAPE {100 * np.mean(np.abs(p / y - 1)):.2f}%  bias {100 * np.mean(p / y - 1):+.2f}%")
for k in (1, 2, 3, 4, 7, 14, 28):
    stale = (te.dt - pd.Timedelta(k, unit="D")).map(day_idx).to_numpy()
    p = m.predict(te.drop(columns="dt").assign(market_index=stale), strict=False)
    need = np.quantile(np.abs(np.log(p / y)), 0.90)
    print(f"   index from {k:2d} day(s) away: coverage {100 * np.mean(np.abs(np.log(p / y)) <= q['standard']):.1f}%  MAPE {100 * np.mean(np.abs(p / y - 1)):.2f}%  bias {100 * np.mean(p / y - 1):+.2f}%  half-width that would cover 90%: +/-{100 * (np.exp(need) - 1):.2f}%")
