"""Feasibility of a 1-30 day-ahead forecast with today's data (posted_rate as the only price series).

v2 wants bid/ask forecasts for the next 1-30 days. The repo has no bid/ask history, so this measures
the closest available thing: how well posted_rate can be forecast h days ahead when the future
market_index is NOT known at forecast time. For each month-end cutoff T (Mar..Sep 2025) the model is
fitted on dates <= T and scores days T+1..T+30 under four information sets:

  observed index   : uses each load's own market_index (not available in advance; upper bound)
  calendar forecast: market_index removed -> the model's MarketIndexForecaster (fit <= T)
  persistence      : last 28-day mean level as of T + day-of-week offsets estimated <= T
  lane P50         : the v2 Sales reference (frozen lane x equipment median, history <= T)

Usage: python -I v04_horizon_feasibility.py <export of v2 working tree>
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
CUTS = ["2025-03-31", "2025-04-30", "2025-05-31", "2025-06-30", "2025-07-31", "2025-08-31", "2025-09-30"]
ARMS = ["observed index", "calendar forecast", "persistence", "lane P50"]

rows = []
for cut in CUTS:
    T = pd.Timestamp(cut)
    hist = df[df.dt <= T]
    te = df[(df.dt > T) & (df.dt <= T + pd.Timedelta(30, unit="D")) & band].copy()
    model = FreightRateModel().fit(hist.drop(columns="dt"))
    x = te.drop(columns="dt")
    te["observed index"] = model.predict(x, strict=False)
    blind = x.assign(market_index=np.nan)
    te["calendar forecast"] = model.predict(blind, strict=False)
    daily = hist.groupby("dt").market_index.mean()
    recent = daily.loc[T - pd.Timedelta(55, unit="D"):]
    dow = recent.groupby(recent.index.dayofweek).mean() - recent.mean()
    level = daily.loc[T - pd.Timedelta(27, unit="D"):].mean()
    snap = {d.strftime("%Y-%m-%d"): float(level + dow.get(d.dayofweek, 0.0)) for d in pd.date_range(T + pd.Timedelta(1, unit="D"), periods=30)}
    te["persistence"] = model.predict(blind, strict=False, external_mi_by_date=snap)
    book = price_book(filter_training_labels(hist.drop(columns="dt")).clean_frame)
    te["lane P50"] = [book.get(k, {}).get("p50_usd", np.nan) for k in te[COLUMNS].itertuples(index=False, name=None)]
    te["h"] = (te.dt - T).dt.days
    te["cut"] = cut
    idx_fc = pd.Series(snap)
    te["idx_err_persist"] = te.dt.dt.strftime("%Y-%m-%d").map(idx_fc) - te.dt.map(df.groupby("dt").market_index.mean())
    rows.append(te)
t = pd.concat(rows)
t["bucket"] = pd.cut(t.h, [0, 7, 14, 21, 30], labels=["1-7", "8-14", "15-21", "22-30"])

print("=" * 100)
print("1. POOLED OVER 7 CUTOFFS, BY DAYS AHEAD (score = 100*(1-WAPE); MAPE %; bias %)")
out = []
for b, g in t.groupby("bucket", observed=True):
    row = {"days ahead": b, "n": len(g)}
    for arm in ARMS:
        gg = g[g[arm].notna()]
        m = fs.point_metrics(gg.posted_rate, gg[arm])
        row[f"{arm} | score"] = m["score"]; row[f"{arm} | MAPE"] = m["mape_pct"]; row[f"{arm} | bias"] = m["bias_pct"]
    out.append(row)
tab = pd.DataFrame(out).set_index("days ahead")
for metric in ("score", "MAPE", "bias"):
    print(f"\n{metric}:")
    print(tab[["n"] + [c for c in tab.columns if c.endswith("| " + metric)]].rename(columns=lambda c: c.split(" | ")[0]).round(2).to_string())

print("\n" + "=" * 100)
print("2. BY CUTOFF, ALL 30 DAYS: the error of index-blind forecasts is a level error that changes sign with the market regime")
out = []
for cut, g in t.groupby("cut"):
    row = {"cutoff": cut, "n": len(g), "index error (persistence)": g.idx_err_persist.mean()}
    for arm in ARMS:
        gg = g[g[arm].notna()]
        m = fs.point_metrics(gg.posted_rate, gg[arm])
        row[f"{arm} score"] = m["score"]; row[f"{arm} bias%"] = m["bias_pct"]
    out.append(row)
print(pd.DataFrame(out).set_index("cutoff").round(2).to_string())

print("\n" + "=" * 100)
print("3. SPREAD ACROSS CUTOFFS OF THE 30-DAY SCORE AND BIAS (what a single backtest window would hide)")
for arm in ARMS:
    sc, bi = [], []
    for cut, g in t.groupby("cut"):
        gg = g[g[arm].notna()]
        m = fs.point_metrics(gg.posted_rate, gg[arm]); sc.append(m["score"]); bi.append(m["bias_pct"])
    print(f"   {arm:18s} score {min(sc):.2f} .. {max(sc):.2f} (mean {np.mean(sc):.2f}) | bias {min(bi):+.2f}% .. {max(bi):+.2f}% | coverage {100 * t[arm].notna().mean():.1f}%")
c = t[t["lane P50"].notna()]
for a, b in (("persistence", "observed index"), ("persistence", "calendar forecast"), ("lane P50", "persistence")):
    r = fs.paired_block_bootstrap(c.dt, c.posted_rate, c[b], c[a], "mae", folds=c.cut)
    print(f"   MAE {a} minus {b}: {r['point']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] USD/load (paired day-block bootstrap, {r['n_blocks']} days)")
