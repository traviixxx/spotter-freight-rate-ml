"""How good is the v2 Sales reference (frozen lane x equipment P49/P50/P51 of posted_rate) as a price?

Out-of-time backtest on the same 4 expanding folds as train.py: history <= T builds the price book
(src.historical_prices.price_book, exactly as v2 does), the next two months are scored. The model
(FreightRateModel) is fitted on the same history and scored on the same rows.

Usage: python -I v01_reference_backtest.py <export of the v2 working tree>
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

ROOT = sys.argv[1]
sys.path.insert(0, ROOT)
warnings.simplefilter("ignore")

from src import fstats as fs  # noqa: E402
from src.contracts import filter_training_labels  # noqa: E402
from src.historical_prices import COLUMNS, price_book  # noqa: E402
from src.model import FreightRateModel  # noqa: E402

pd.set_option("display.width", 220)
df = pd.read_csv(f"{ROOT}/data/train_test.csv")
df["dt"] = pd.to_datetime(df.date)
rpm = df.posted_rate / df.distance
band = (rpm > 1.30) & (rpm < 3.80)
FOLDS = [("F1", "2025-04-30", "2025-05-01", "2025-06-30"), ("F2", "2025-06-30", "2025-07-01", "2025-08-31"),
         ("F3", "2025-07-31", "2025-08-01", "2025-09-30"), ("F4", "2025-08-31", "2025-09-01", "2025-10-31")]

rows = []
for name, tr_end, a, b in FOLDS:
    hist = df[df.dt <= tr_end].drop(columns="dt")
    clean = filter_training_labels(hist).clean_frame
    te = df[(df.dt >= a) & (df.dt <= b) & band].copy()
    book = price_book(clean)
    ref = [book.get(k, {}) for k in te[COLUMNS].itertuples(index=False, name=None)]
    te["p49"] = [r.get("p49_usd", np.nan) for r in ref]
    te["p50"] = [r.get("p50_usd", np.nan) for r in ref]
    te["p51"] = [r.get("p51_usd", np.nan) for r in ref]
    te["ref_n"] = [r.get("reference_n", 0) for r in ref]
    # same group, but normalised by distance: median RPM x this load's distance
    med_rpm = (clean.posted_rate / clean.distance).groupby([clean[c] for c in COLUMNS]).median()
    te["p50_rpm"] = [med_rpm.get(k, np.nan) for k in te[COLUMNS].itertuples(index=False, name=None)] * te.distance.to_numpy()
    te["model"] = FreightRateModel().fit(hist).predict(te.drop(columns=["dt", "p49", "p50", "p51", "ref_n", "p50_rpm"]), strict=False)
    te["fold"] = name
    rows.append(te)
    print(f"{name}: history {len(clean)} clean rows, book groups {len(book)}, test {len(te)}", flush=True)
t = pd.concat(rows)
t["covered"] = t.p50.notna()
t.to_csv(sys.argv[2] + "/v01_rows.csv.gz", index=False, columns=["load_id", "fold", "date", "posted_rate", "distance", "p49", "p50", "p51", "ref_n", "p50_rpm", "model"]) if len(sys.argv) > 2 else None


def m(y, p):
    r = fs.point_metrics(y, p)
    return f"score={r['score']:.2f} MAE=${r['mae']:.2f} MAPE={r['mape_pct']:.2f}% bias={r['bias_pct']:+.2f}% within5={100 * r['within_0.05']:.1f}%"


print("\n" + "=" * 100)
print("1. COVERAGE AND ACCURACY BY FOLD (reference exists only when the lane x equipment group was seen in history)")
for name, g in t.groupby("fold"):
    c = g[g.covered]
    print(f"{name}: coverage {100 * g.covered.mean():.1f}% ({len(c)}/{len(g)}) | median reference_n {int(c.ref_n.median())}")
    print(f"     P50 (USD/trip, as v2)       {m(c.posted_rate, c.p50)}")
    print(f"     P50 of RPM x distance       {m(c.posted_rate, c.p50_rpm)}")
    print(f"     model, same covered rows    {m(c.posted_rate, c.model)}")
    print(f"     model, all rows             {m(g.posted_rate, g.model)}")
c = t[t.covered]
print(f"POOLED covered rows n={len(c)} ({100 * t.covered.mean():.1f}% of {len(t)})")
print(f"     P50 (as v2)                 {m(c.posted_rate, c.p50)}")
print(f"     P50 of RPM x distance       {m(c.posted_rate, c.p50_rpm)}")
print(f"     model                       {m(c.posted_rate, c.model)}")
for stat in ("mae", "score"):
    r = fs.paired_block_bootstrap(c.dt, c.posted_rate, c.model, c.p50, stat, folds=c.fold)
    print(f"     P50 minus model, {stat}: {r['point']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] (paired day-block bootstrap, shared day weights)")

print("\n" + "=" * 100)
print("2. BY NUMBER OF HISTORICAL ROWS BEHIND THE REFERENCE (pooled folds)")
t["n_bucket"] = pd.cut(t.ref_n, [-1, 0, 1, 2, 5, 10, 1000], labels=["0 (no reference)", "1", "2", "3-5", "6-10", ">10"])
out = []
for bkt, g in t.groupby("n_bucket", observed=True):
    row = {"reference_n": bkt, "rows": len(g), "share_%": 100 * len(g) / len(t), "model_MAPE": 100 * np.mean(np.abs(g.model / g.posted_rate - 1))}
    if g.covered.any():
        row.update(P50_MAPE=100 * np.mean(np.abs(g.p50 / g.posted_rate - 1)), P50_within5=100 * np.mean(np.abs(g.p50 / g.posted_rate - 1) <= .05),
                   P49_P51_width_med_pct=100 * np.median((g.p51 - g.p49) / g.p50), in_P49_P51_pct=100 * np.mean((g.posted_rate >= g.p49) & (g.posted_rate <= g.p51)))
    out.append(row)
print(pd.DataFrame(out).set_index("reference_n").round(2).to_string())

print("\n" + "=" * 100)
print("3. THE P49-P51 'BAND' VERSUS THE MODEL'S 90% BAND (F4, model conformal q for the standard tier from validation_metrics.json)")
import json  # noqa: E402
q_std = json.load(open(f"{ROOT}/reports/validation_metrics.json"))["tiered_conformal_90"]["deployed_q_by_tier"]["standard"]
f4 = t[(t.fold == "F4") & t.covered]
print(f"   P49-P51: median full width {100 * np.median((f4.p51 - f4.p49) / f4.p50):.2f}% of P50; contains the realised price for "
      f"{100 * np.mean((f4.posted_rate >= f4.p49) & (f4.posted_rate <= f4.p51)):.2f}% of loads")
print(f"   model +/- exp(q) with q={q_std}: contains {100 * np.mean(np.abs(np.log(f4.model / f4.posted_rate)) <= q_std):.1f}%")
print(f"   to contain 90% of realised prices around P50 you need +/-{100 * (np.exp(np.quantile(np.abs(np.log(f4.p50 / f4.posted_rate)), .9)) - 1):.1f}%")

print("\n" + "=" * 100)
print("4. WHY P50 IS LOOSE: spread of what gets pooled inside one lane x equipment group (full Jan-Oct clean history)")
clean = filter_training_labels(df.drop(columns="dt")).clean_frame
g = clean.groupby(COLUMNS)
big = g.filter(lambda x: len(x) >= 5)
gg = big.groupby(COLUMNS)
print(f"   groups: {g.ngroups}, median rows/group {int(g.size().median())}; groups with >=5 rows: {gg.ngroups}")
print(f"   within-group (>=5 rows) relative range of posted_rate: median {100 * ((gg.posted_rate.max() - gg.posted_rate.min()) / gg.posted_rate.median()).median():.1f}%")
print(f"   within-group relative range of distance: median {100 * ((gg.distance.max() - gg.distance.min()) / gg.distance.median()).median():.1f}%, "
      f"of RPM: median {100 * (gg.apply(lambda x: (x.posted_rate / x.distance).max() - (x.posted_rate / x.distance).min(), include_groups=False) / gg.apply(lambda x: (x.posted_rate / x.distance).median(), include_groups=False)).median():.1f}%")

print("\n" + "=" * 100)
print("5. VALIDATION (Nov-Dec, no labels): reference versus the model's own prediction, from the committed decisions file")
d = pd.read_csv(f"{ROOT}/reports/validation_pricing_decisions.csv")
has = d.p50_usd.notna()
print(f"   loads with a reference: {has.sum()}/{len(d)} ({100 * has.mean():.1f}%); reason counts {d.reason.value_counts().to_dict()}")
print(f"   reference_n quantiles (covered): {d.loc[has, 'reference_n'].quantile([.1, .25, .5, .75, .9]).to_dict()}; share n<3: {100 * (d.loc[has, 'reference_n'] < 3).mean():.1f}%, n=1: {100 * (d.loc[has, 'reference_n'] == 1).mean():.1f}%")
r = d.loc[has, "p50_usd"] / d.loc[has, "predicted_rate"] - 1
print(f"   P50 / model - 1: mean {100 * r.mean():+.2f}%, median |.| {100 * r.abs().median():.2f}%, P90 |.| {100 * r.abs().quantile(.9):.2f}%, max {100 * r.abs().max():.1f}%")
outside = (d.loc[has, "p50_usd"] < d.loc[has, "band_lo_90"]) | (d.loc[has, "p50_usd"] > d.loc[has, "band_hi_90"])
print(f"   P50 outside the model's own 90% band: {100 * outside.mean():.1f}% of covered loads")
unseen = d.confidence_tier.eq("unseen_city")
print(f"   unseen-city loads without a reference: {int((unseen & ~has).sum())}/{int(unseen.sum())}; other loads without a reference: {int((~unseen & ~has).sum())}")
