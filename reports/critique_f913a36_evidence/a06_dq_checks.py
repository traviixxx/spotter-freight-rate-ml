"""DataOps checks: audit the label-outlier filter against a target proxy, test a scale-free filter,
quantify staleness of market_index, duplicated constants, and DQ-rate drift."""
from __future__ import annotations

import re
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

SNAP = sys.argv[1]
sys.path.insert(0, SNAP)

from src.features import FreightFeatureProcessor  # noqa: E402

warnings.simplefilter("ignore")
pd.set_option("display.width", 220)

tr = pd.read_csv(f"{SNAP}/data/train_test.csv")
va = pd.read_csv(f"{SNAP}/data/validation.csv")
tr["dt"] = pd.to_datetime(tr["date"]); va["dt"] = pd.to_datetime(va["date"])
tr["month"] = tr.dt.dt.month
tr["rpm"] = tr.posted_rate / tr.distance
band = (tr.rpm > 1.30) & (tr.rpm < 3.80)

print("=" * 100)
print("1. AGREEMENT OF THE RPM-BAND FILTER USING quote_signal (9 'leak' months)")
leak_months = [1, 2, 3, 4, 5, 6, 7, 9, 10]
tp = fp = fn = tn = 0
worst_inband = []
for m in leak_months:
    g = tr[tr.month == m]
    gc = g[band[g.index]]
    b, a = np.polyfit(gc.rpm, gc.quote_signal, 1)
    sd = float(np.std(gc.quote_signal - (a + b * gc.rpm)))
    z = (g.quote_signal - (a + b * g.rpm)) / sd      # disagreement between reported rate and quote_signal
    disagree = z.abs() > 6
    flagged = ~band[g.index]
    tp += int((flagged & disagree).sum()); fp += int((flagged & ~disagree).sum())
    fn += int((~flagged & disagree).sum()); tn += int((~flagged & ~disagree).sum())
    worst_inband.append(float(z[~flagged].abs().max()))
print(f"rows flagged by RPM band AND contradicted by quote_signal (proxy agreement): {tp}")
print(f"rows flagged by RPM band but consistent with quote_signal (proxy disagreement):  {fp}")
print(f"rows inside the band but contradicted by quote_signal (proxy disagreement):   {fn}")
print(f"rows inside the band and consistent:                                          {tn}")
print("largest in-band |z| per leak month:", np.round(worst_inband, 2))
aug = tr[tr.month == 8]
print(f"August (no quote_signal relationship): {int((~band[aug.index]).sum())} rows flagged by the band cannot be audited this way")

print("\n" + "=" * 100)
print("2. SCALE-FREE ALTERNATIVE: robust residual screen WITHOUT the absolute RPM band")
fz = FreightFeatureProcessor().fit(tr)
proc = fz.transform_dataframe(tr)
X = fz.build_structural_matrix(proc)
y = np.log(tr.posted_rate.values)
keep = np.ones(len(tr), bool)
for it in range(4):
    res = y - Ridge(alpha=1.0).fit(X[keep], y[keep]).predict(X)
    mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
    new_keep = np.abs(res) <= 6 * mad
    print(f"   iter {it}: MAD sigma={mad * 100:.3f}%  flagged={int((~new_keep).sum())}  overlap with RPM-band set={int((~new_keep & ~band.values).sum())}  band-only={int((new_keep & ~band.values).sum())}  residual-only={int((~new_keep & band.values).sum())}")
    if (new_keep == keep).all():
        break
    keep = new_keep
print(f"   smallest |residual| among RPM-band-flagged rows: {np.abs(res[~band.values]).min() * 100:.1f}%  | largest |residual| among in-band rows: {np.abs(res[band.values]).max() * 100:.1f}% ({np.abs(res[band.values]).max() / mad:.1f} MAD)")
print("   in-band rows beyond 4.5 MAD (what the code's second stage targets):", int((np.abs(res[band.values]) > 4.5 * mad).sum()))
rat = tr.loc[~band, "posted_rate"].values / np.exp(y[~band.values] - res[~band.values])
print("   corruption multipliers (reported / expected) quantiles:", np.round(np.quantile(rat, [0, .05, .25, .5, .75, .95, 1]), 3))
print("   low cluster: n=%d range %.3f-%.3f | high cluster: n=%d range %.3f-%.3f" % ((rat < 1).sum(), rat[rat < 1].min(), rat[rat < 1].max(), (rat > 1).sum(), rat[rat > 1].min(), rat[rat > 1].max()))
legit = tr[band]
print(f"   legit RPM range in train: {legit.rpm.min():.3f} .. {legit.rpm.max():.3f}; band = (1.30, 3.80); headroom above legit max = {(3.80 / legit.rpm.max() - 1) * 100:.1f}%, below legit min = {(1 - 1.30 / legit.rpm.min()) * 100:.1f}%")
print("   legit max RPM by month:", legit.groupby("month").rpm.max().round(3).to_dict())
print("   legit p99.9 RPM by month:", legit.groupby("month").rpm.quantile(.999).round(3).to_dict())

print("\n" + "=" * 100)
print("3. WHERE DO THE BAND CONSTANTS LIVE? (duplicated magic numbers)")
for f in ("train.py", "src/model.py", "src/features.py", "predict.py"):
    txt = open(f"{SNAP}/{f}").read().splitlines()
    for i, line in enumerate(txt, 1):
        if re.search(r"1\.30|3\.80|4\.5 \*|47500|>= 5,|0\.81", line):
            print(f"   {f}:{i}: {line.strip()[:120]}")

print("\n" + "=" * 100)
print("4. DATA-QUALITY INCIDENT RATES: development vs scoring set")
rows = []
for name, f in (("weight missing", lambda d: d.weight.isna()), ("weight negative", lambda d: d.weight < 0), ("market_index missing", lambda d: d.market_index.isna()), ("any of the three", lambda d: d.weight.isna() | (d.weight < 0) | d.market_index.isna())):
    a, b = f(tr).mean() * 100, f(va).mean() * 100
    rows.append((name, int(f(tr).sum()), round(a, 3), int(f(va).sum()), round(b, 3), round(b / a, 2)))
print(pd.DataFrame(rows, columns=["issue", "train_n", "train_%", "val_n", "val_%", "ratio"]).to_string(index=False))
t = tr.assign(any_dq=tr.weight.isna() | (tr.weight < 0) | tr.market_index.isna())
print("monthly 'any DQ issue' rate in train (%):", (t.groupby("month").any_dq.mean() * 100).round(2).to_dict())
v = va.assign(any_dq=va.weight.isna() | (va.weight < 0) | va.market_index.isna())
print("monthly rate in validation (%):", (v.groupby(v.dt.dt.month).any_dq.mean() * 100).round(2).to_dict())
print("weekly rate in validation (%):", (v.groupby(v.dt.dt.isocalendar().week).any_dq.mean() * 100).round(2).to_dict())

print("\n" + "=" * 100)
print("5. HOW MUCH DOES A STALE market_index COST? (elasticity ~0.20 log-rate per index unit)")
allmi = pd.concat([tr[["dt", "market_index"]], va[["dt", "market_index"]]])
daily = allmi.groupby("dt").market_index.mean().asfreq("D")
cutoff = tr.dt.max()
future = daily.loc[va.dt.min():va.dt.max()]
history = daily.loc[:cutoff]
assert history.index.max() < future.index.min()
dow = history.groupby(history.index.dayofweek).mean()
print(f"   weekday levels fit through {cutoff.date()}, evaluated {future.index.min().date()} to {future.index.max().date()}")
for lag in (1, 2, 3, 7):
    prior = daily.shift(lag).reindex(future.index)
    delta = (future - prior).abs().dropna()
    print(f"   D-{lag} n={len(delta)} index MAE={delta.mean():.4f} p95={delta.quantile(.95):.4f} -> mean/p95/max log-price sensitivity (%, coefficient 0.20): {20 * delta.mean():.3f}/{20 * delta.quantile(.95):.3f}/{20 * delta.max():.3f}")
weekday = future.index.dayofweek
adjustment = dow.reindex(weekday).to_numpy() - dow.reindex((weekday - 1) % 7).to_numpy()
adjusted = daily.shift(1).reindex(future.index) + adjustment
delta = (future - adjusted).abs().dropna()
print(f"   adjusted D-1 n={len(delta)} index MAE={delta.mean():.4f} p95={delta.quantile(.95):.4f} -> mean/p95/max log-price sensitivity (%): {20 * delta.mean():.3f}/{20 * delta.quantile(.95):.3f}/{20 * delta.max():.3f}")
within = allmi.groupby("dt").market_index.std().mean()
print(f"   for comparison: row-level reading noise within a day SD={within:.4f} -> {within * 0.12 * 100:.2f}% of quote via the row-level coefficient (0.12)")

print("\n" + "=" * 100)
print("6. GEOMETRY CONSISTENCY CHECK THE PIPELINE NEVER RUNS (circuity = road distance / great-circle)")
for name, d in (("train", tr), ("val", va)):
    p = fz.transform_dataframe(d)
    c = p.circuity
    print(f"   [{name}] circuity p0.1={c.quantile(.001):.3f} p50={c.median():.3f} p99.9={c.quantile(.999):.3f} max={c.max():.2f} | rows with circuity>2: {int((c > 2).sum())} ({(c > 2).mean() * 100:.3f}%), >1.5: {int((c > 1.5).sum())}")
    odd = p[c > 2].groupby(["pickup", "delivery"]).agg(n=("distance", "size"), dist=("distance", "median"), hav=("hav", "median")).reset_index()
    print(odd.round(2).to_string(index=False))
print("   rows at the distance floor (distance==70.0): train", int((tr.distance == 70.0).sum()), "val", int((va.distance == 70.0).sum()))
