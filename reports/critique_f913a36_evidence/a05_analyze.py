"""Analyse per-row CV outputs: ablations with CIs, horizon bias, segments, tails, noise floor,
interval calibration, lane-EB calibration, guardrail demo, forecaster stability."""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

SNAP = sys.argv[1]
OUT = sys.argv[2]
sys.path.insert(0, SNAP)

from src.features import MarketIndexForecaster  # noqa: E402

warnings.simplefilter("ignore")
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 300)

df = pd.read_csv(f"{SNAP}/data/train_test.csv")
df["dt"] = pd.to_datetime(df["date"])
va = pd.read_csv(f"{SNAP}/data/validation.csv")
va["dt"] = pd.to_datetime(va["date"])
cv = pd.read_csv(f"{OUT}/cv_rows.csv")
cv["lerr"] = np.log(cv["pred"] / cv["y"])          # log error, >0 = over-prediction
cv["pe"] = (cv["pred"] / cv["y"] - 1) * 100       # signed % error
cv["ape"] = cv["pe"].abs()
cv["se"] = (cv["pred"] - cv["y"]) ** 2
cv["ae"] = (cv["pred"] - cv["y"]).abs()
cv = cv.merge(df[["load_id", "dt", "pickup", "delivery", "distance", "equipment", "weight", "market_index"]], on="load_id", how="left")
FOLDS = ["F1_JanApr_MayJun", "F2_JanJun_JulAug", "F3_JanJul_AugSep", "F4_JanAug_SepOct"]
FOLD_START = {"F1_JanApr_MayJun": "2025-05-01", "F2_JanJun_JulAug": "2025-07-01", "F3_JanJul_AugSep": "2025-08-01", "F4_JanAug_SepOct": "2025-09-01"}
FOLD_TR_END = {"F1_JanApr_MayJun": "2025-04-30", "F2_JanJun_JulAug": "2025-06-30", "F3_JanJul_AugSep": "2025-07-31", "F4_JanAug_SepOct": "2025-08-31"}
tc = cv[cv["split"].isin(FOLDS)].copy()


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


print("=" * 110)
print("1. PER-FOLD METRICS (reproduction of validation_metrics.json for final_hybrid) + ABLATIONS")
rows = []
for (cfg, sp), g in tc.groupby(["config", "split"]):
    rows.append({"config": cfg, "split": sp[:2], "n": len(g), "RMSE": np.sqrt(g.se.mean()), "MAE": g.ae.mean(), "MAPE": g.ape.mean(), "bias_pct": g.pe.mean(), "R2": r2(g.y.values, g.pred.values)})
pf = pd.DataFrame(rows)
piv = pf.pivot(index="config", columns="split", values="RMSE")
piv["mean_RMSE"] = piv.mean(axis=1)
piv["mean_MAE"] = pf.groupby("config")["MAE"].mean()
piv["mean_MAPE"] = pf.groupby("config")["MAPE"].mean()
piv["mean_R2"] = pf.groupby("config")["R2"].mean()
piv = piv.sort_values("mean_RMSE")
print(piv.round(4).to_string())
print("\nper-fold signed bias (%) by config:")
print(pf.pivot(index="config", columns="split", values="bias_pct").loc[piv.index].round(3).to_string())

print("\n" + "=" * 110)
print("2. PAIRED DAY-BLOCK BOOTSTRAP: each config minus final_hybrid (mean-of-4-fold RMSE, pooled MAPE)")
base = tc[tc.config == "final_hybrid"][["load_id", "split", "dt", "se", "ape", "ae"]].rename(columns={"se": "se0", "ape": "ape0", "ae": "ae0"})
rng = np.random.RandomState(0)
B = 2000
for cfg in [c for c in piv.index if c != "final_hybrid"]:
    m = base.merge(tc[tc.config == cfg][["load_id", "split", "se", "ape", "ae"]], on=["load_id", "split"])
    blocks = m.groupby(["split", "dt"]).agg(n=("se", "size"), se0=("se0", "sum"), se1=("se", "sum"), ape0=("ape0", "sum"), ape1=("ape", "sum")).reset_index()
    d_rmse, d_mape = [], []
    per_split = {s: g.reset_index(drop=True) for s, g in blocks.groupby("split")}
    for _ in range(B):
        r0, r1, a0, a1, nn = [], [], 0.0, 0.0, 0
        for s, g in per_split.items():
            idx = rng.randint(0, len(g), len(g))
            gg = g.iloc[idx]
            n = gg.n.sum()
            r0.append(np.sqrt(gg.se0.sum() / n)); r1.append(np.sqrt(gg.se1.sum() / n))
            a0 += gg.ape0.sum(); a1 += gg.ape1.sum(); nn += n
        d_rmse.append(np.mean(r1) - np.mean(r0)); d_mape.append(a1 / nn - a0 / nn)
    d_rmse, d_mape = np.array(d_rmse), np.array(d_mape)
    print(f"{cfg:24s} dRMSE=${np.mean(d_rmse):+7.2f} [95% CI {np.quantile(d_rmse, .025):+7.2f}, {np.quantile(d_rmse, .975):+7.2f}]   dMAPE={np.mean(d_mape):+.4f}pp [95% CI {np.quantile(d_mape, .025):+.4f}, {np.quantile(d_mape, .975):+.4f}]   P(worse than final)={np.mean(d_rmse > 0):.3f}")

print("\n" + "=" * 110)
print("3. SYSTEMATIC BIAS OVER THE FORECAST HORIZON (final_hybrid) - a level error that does not average out across loads")
fh = tc[tc.config == "final_hybrid"].copy()
fh["week"] = [(d - pd.Timestamp(FOLD_START[s])).days // 7 + 1 for d, s in zip(fh.dt, fh.split)]
fh["month_ix"] = [1 if d.month == pd.Timestamp(FOLD_START[s]).month else 2 for d, s in zip(fh.dt, fh.split)]
wk = fh.pivot_table(index="week", columns=fh.split.str[:2], values="pe", aggfunc="mean")
wk["all"] = fh.groupby("week")["pe"].mean()
print("mean signed % error by week since training cutoff:")
print(wk.round(3).to_string())
print("\nby horizon month (1 = first month after cutoff):")
print(fh.pivot_table(index="month_ix", columns=fh.split.str[:2], values="pe", aggfunc="mean").round(3).to_string())
daily = fh.groupby(["split", "dt"])["pe"].mean().reset_index()
for s, g in daily.groupby("split"):
    print(f"   {s}: daily-mean bias SD={g.pe.std():.3f}pp ; worst day {g.pe.min():+.2f}% / {g.pe.max():+.2f}% ; share of days with |bias|>0.5pp: {np.mean(g.pe.abs() > 0.5) * 100:.0f}%")
tot_var = fh.groupby("split")["lerr"].var()
day_var = fh.groupby(["split", "dt"])["lerr"].mean().groupby("split").var()
print("share of log-error variance that is a common same-day component (between-day var / total var):", (day_var / tot_var).round(4).to_dict())
eoq = fh[fh.dt.dt.month.isin([6, 9])].copy()
eoq["third"] = pd.cut((eoq.dt.dt.day - 1) / (eoq.dt.dt.days_in_month - 1), [-.01, 1 / 3, 2 / 3, 1.0], labels=["early", "mid", "late"])
print("EOQ months in test (Jun in F1, Sep in F3/F4): bias % by third of month and equipment:")
print(eoq.pivot_table(index=["split", "equipment"], columns="third", values="pe", aggfunc="mean", observed=True).round(3).to_string())

print("\n" + "=" * 110)
print("4. ERROR TAILS (final_hybrid, all 4 folds pooled, clean-label rows)")
q = fh.ape.quantile([.5, .8, .9, .95, .99, .999, 1.0])
print("abs % error quantiles:", q.round(3).to_dict())
print("share of quotes off by >2%%: %.2f%% | >3%%: %.2f%% | >5%%: %.3f%% | >10%%: %.4f%%" % tuple(np.mean(fh.ape > t) * 100 for t in (2, 3, 5, 10)))
print("abs $ error quantiles:", fh.ae.quantile([.5, .9, .95, .99, 1.0]).round(2).to_dict())
print("log-error SD by fold (%):", (fh.groupby("split")["lerr"].std() * 100).round(3).to_dict(), "| excess kurtosis:", fh.groupby("split")["lerr"].apply(lambda s: round(float(s.kurt()), 3)).to_dict())
z = (fh.lerr - fh.lerr.mean()) / fh.lerr.std()
print("normality: P(|z|>1.96)=%.4f (normal 0.05), P(|z|>2.58)=%.4f (normal 0.01), P(|z|>3.29)=%.5f (normal 0.001)" % (np.mean(z.abs() > 1.96), np.mean(z.abs() > 2.58), np.mean(z.abs() > 3.29)))

print("\n" + "=" * 110)
print("5. SEGMENTS (final_hybrid pooled): where is the quote weakest?")
fh["dist_bucket"] = pd.cut(fh.distance, [0, 150, 300, 600, 1200, 2000, 4000])
fh["weight_status"] = np.select([fh.weight.isna(), fh.weight < 0, fh.weight >= 47500], ["missing", "negative(sign-flipped)", "at 47.5k cap"], "normal")
fh["mi_status"] = np.where(fh.market_index.isna(), "missing", "present")
lane_counts = {}
for s in FOLDS:
    trn = df[df.dt <= FOLD_TR_END[s]]
    lane_counts[s] = trn.groupby(["pickup", "delivery"]).size().to_dict()
fh["lane_n"] = [lane_counts[s].get((p, d), 0) for s, p, d in zip(fh.split, fh.pickup, fh.delivery)]
fh["lane_bucket"] = pd.cut(fh.lane_n, [-1, 0, 2, 5, 10, 100], labels=["0 (new lane)", "1-2", "3-5", "6-10", ">10"])
fh["dow"] = fh.dt.dt.day_name().str[:3]


def seg(col):
    g = fh.groupby(col, observed=True)
    t = pd.DataFrame({"n": g.size(), "MAPE": g.ape.mean(), "bias%": g.pe.mean(), "logSD%": g.lerr.std() * 100, "P90|%|": g.ape.quantile(.9), "P99|%|": g.ape.quantile(.99), ">3%": g.ape.apply(lambda s: np.mean(s > 3) * 100), "MAE$": g.ae.mean(), "RMSE$": g.se.apply(lambda s: np.sqrt(s.mean()))})
    print(f"\n-- by {col} --")
    print(t.round(3).to_string())
    return t


seg_tables = {c: seg(c) for c in ["equipment", "dist_bucket", "weight_status", "mi_status", "lane_bucket", "dow"]}
# does the negative-weight repair hold? compare to treating them as normal rows of similar |weight|
neg = fh[fh.weight < 0]
print("\nsign-flipped weight rows: n=%d, bias=%.3f%% (SE %.3f), MAPE=%.3f%% vs normal-weight MAPE=%.3f%%" % (len(neg), neg.pe.mean(), neg.pe.std() / np.sqrt(len(neg)), neg.ape.mean(), fh[fh.weight_status == "normal"].ape.mean()))
miss = fh[fh.weight.isna()]
print("missing weight rows: n=%d, bias=%.3f%% (SE %.3f), MAPE=%.3f%%, logSD=%.3f%%" % (len(miss), miss.pe.mean(), miss.pe.std() / np.sqrt(len(miss)), miss.ape.mean(), miss.lerr.std() * 100))
# composition reweighting to the validation mix of DQ issues
va_mix = {"missing": va.weight.isna().mean(), "negative(sign-flipped)": (va.weight < 0).mean(), "at 47.5k cap": (va.weight >= 47500).mean()}
va_mix["normal"] = 1 - sum(va_mix.values())
tr_mix = fh.weight_status.value_counts(normalize=True).to_dict()
w_tab = seg_tables["weight_status"]
print("weight-status mix CV test rows:", {k: round(v * 100, 2) for k, v in tr_mix.items()}, "| validation:", {k: round(v * 100, 2) for k, v in va_mix.items()})
print("MAPE reweighted to validation weight-status mix: %.4f%% (vs %.4f%% in CV)" % (sum(w_tab.loc[k, "MAPE"] * v for k, v in va_mix.items()), fh.ape.mean()))

print("\n" + "=" * 110)
print("6. MODEL-FREE NOISE FLOOR from same-lane / same-day / same-equipment load pairs (city, market and calendar effects cancel)")
c = df[((df.posted_rate / df.distance) > 1.3) & ((df.posted_rate / df.distance) < 3.8) & df.weight.notna() & (df.weight > 0)].copy()
c["k"] = c.pickup + "|" + c.delivery + "|" + c.equipment + "|" + c.date
grp = c.groupby("k")
pairs = []
for _, g in grp:
    if len(g) >= 2:
        g = g.sort_values("load_id")
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            pairs.append((np.log(a.posted_rate / b.posted_rate), np.log(a.distance / b.distance), a.weight, b.weight, (a.market_index - b.market_index) if pd.notna(a.market_index) and pd.notna(b.market_index) else np.nan, a.distance))
P = pd.DataFrame(pairs, columns=["dlr", "dld", "w1", "w2", "dmi", "dist"]).dropna()


def wbasis(w):
    return np.column_stack([w / 1e4, (w / 1e4) ** 2, np.tanh((w - 30500) / 7000), np.tanh((w - 25500) / 4500), np.tanh((w - 35500) / 4500)])


X = np.column_stack([P.dld, P.dld * np.log(P.dist), wbasis(P.w1.values) - wbasis(P.w2.values), P.dmi])
beta, *_ = np.linalg.lstsq(X, P.dlr.values, rcond=None)
res = P.dlr.values - X @ beta
dof = len(P) - X.shape[1]
sd_pair = np.sqrt(np.sum(res ** 2) / dof)
mad_pair = 1.4826 * np.median(np.abs(res - np.median(res)))
print(f"pairs={len(P)}  residual SD of pair differences={sd_pair * 100:.3f}%  -> per-load noise sigma = SD/sqrt(2) = {sd_pair / np.sqrt(2) * 100:.3f}%  (robust MAD-based: {mad_pair / np.sqrt(2) * 100:.3f}%)")
print(f"   implied floor: MAPE >= {sd_pair / np.sqrt(2) * np.sqrt(2 / np.pi) * 100:.3f}%  ; final_hybrid out-of-time logSD = {fh.lerr.std() * 100:.3f}%, MAPE = {fh.ape.mean():.3f}%")
print(f"   pair-regression coefs: dlog(rate)/dlog(dist)={beta[0]:.3f} (+{beta[1]:.4f}*log d), d/d(mi row-level)={beta[-1]:.4f}")
print(f"   share of final_hybrid error variance above the floor: {max(0.0, 1 - (sd_pair / np.sqrt(2)) ** 2 / fh.lerr.var()) * 100:.1f}%")

print("\n" + "=" * 110)
print("7. PREDICTION INTERVALS: split-conformal on earlier out-of-time folds -> coverage on the last fold (Sep-Oct)")
cal = fh[fh.split.isin(["F1_JanApr_MayJun", "F2_JanJun_JulAug"])]
tst = fh[fh.split == "F4_JanAug_SepOct"].copy()
for nominal in (0.5, 0.8, 0.9, 0.95):
    n = len(cal)
    qv = np.quantile(cal.lerr.abs(), min(1.0, np.ceil((n + 1) * nominal) / n))
    cov = np.mean(tst.lerr.abs() <= qv)
    print(f"nominal {nominal:.0%}: half-width = +/-{(np.exp(qv) - 1) * 100:.2f}% of quote  -> empirical coverage on F4 = {cov * 100:.2f}%  (calibration n={n}, test n={len(tst)})")
q90 = np.quantile(cal.lerr.abs(), np.ceil((len(cal) + 1) * 0.9) / len(cal))
q80 = np.quantile(cal.lerr.abs(), np.ceil((len(cal) + 1) * 0.8) / len(cal))
for col in ["equipment", "weight_status", "mi_status", "dist_bucket", "lane_bucket"]:
    t = tst.groupby(col, observed=True).apply(lambda g: pd.Series({"n": len(g), "cov80": np.mean(g.lerr.abs() <= q80) * 100, "cov90": np.mean(g.lerr.abs() <= q90) * 100}), include_groups=False)
    print(f"coverage of the GLOBAL 80%/90% band on F4 by {col}:")
    print(t.round(2).to_string())
print("\nsame global band applied to rows touching held-out cities (models never saw those cities):")
for sp in sorted(s for s in cv.split.unique() if s.startswith("ST_")):
    g = cv[(cv.config == "final_hybrid") & (cv.split == sp)]
    u = g[g.unseen_city == True]  # noqa: E712
    s_ = g[g.unseen_city == False]  # noqa: E712
    print(f"   {sp:13s} unseen rows n={len(u):5d} MAPE={u.ape.mean():.3f}% bias={u.pe.mean():+.3f}% RMSE=${np.sqrt(u.se.mean()):6.2f} cov80={np.mean(u.lerr.abs() <= q80) * 100:5.1f}% cov90={np.mean(u.lerr.abs() <= q90) * 100:5.1f}% | seen rows MAPE={s_.ape.mean():.3f}% RMSE=${np.sqrt(s_.se.mean()):6.2f} cov90={np.mean(s_.lerr.abs() <= q90) * 100:5.1f}%")
st = cv[(cv.config == "final_hybrid") & cv.split.str.startswith("ST_")]
st_u = st[st.unseen_city == True]  # noqa: E712
by = st_u.groupby("split").apply(lambda g: pd.Series({"RMSE": np.sqrt(g.se.mean()), "MAPE": g.ape.mean(), "bias": g.pe.mean()}), include_groups=False)
print("unseen-city RMSE across the 7 holdout designs: min=$%.2f max=$%.2f mean=$%.2f SD=$%.2f (reported single number: $56.56)" % (by.RMSE.min(), by.RMSE.max(), by.RMSE.mean(), by.RMSE.std()))
nt = cv[(cv.config == "ridge_no_tps_no_eb") & cv.split.str.startswith("ST_") & (cv.unseen_city == True)]  # noqa: E712
print("for reference, structural model WITHOUT spatial interpolation on the same unseen rows: " + ", ".join(f"{sp}: MAPE={g.ape.mean():.2f}% RMSE=${np.sqrt(g.se.mean()):.2f}" for sp, g in nt.groupby("split")))
# per held-out city bias in the hull-edge design: is one city systematically off?
he = cv[(cv.config == "final_hybrid") & (cv.split == "ST_hull_edge") & (cv.unseen_city == True)]  # noqa: E712
hull_set = ["Tampa", "Los Angeles", "San Francisco", "Reno", "Green Bay", "Albany", "Boston", "Providence"]
rows = []
for city in hull_set:
    g = he[(he.pickup == city) | (he.delivery == city)]
    if len(g):
        rows.append((city, len(g), g.pe.mean(), g.ape.mean(), np.mean(g.lerr.abs() <= q90) * 100))
print("hull-edge design, per held-out city (n, bias %, MAPE %, cov90 %):")
print(pd.DataFrame(rows, columns=["city", "n", "bias%", "MAPE%", "cov90%"]).round(3).to_string(index=False))
ro = cv[(cv.config == "final_hybrid") & (cv.split == "ST_orig") & (cv.unseen_city == True)]  # noqa: E712
rows = []
for city in ["Baltimore", "Buffalo", "Dallas", "Fresno", "Madison", "New Orleans", "Phoenix", "Savannah"]:
    g = ro[(ro.pickup == city) | (ro.delivery == city)]
    rows.append((city, len(g), g.pe.mean(), g.ape.mean(), np.mean(g.lerr.abs() <= q90) * 100))
print("original design, per held-out city:")
print(pd.DataFrame(rows, columns=["city", "n", "bias%", "MAPE%", "cov90%"]).round(3).to_string(index=False))

print("\n" + "=" * 110)
print("8. IS THE LANE 'EMPIRICAL BAYES' ADJUSTMENT CALIBRATED OUT-OF-TIME?  (slope 1 = justified, 0 = noise)")
a = tc[tc.config == "final_hybrid"][["load_id", "split", "pred", "y"]].merge(tc[tc.config == "hybrid_no_lane_eb"][["load_id", "split", "pred"]], on=["load_id", "split"], suffixes=("", "_noeb"))
a["adj"] = np.log(a.pred / a.pred_noeb)
a["adj"] = a["adj"] - a.groupby("split")["adj"].transform("median")  # remove the tiny smearing difference
a["need"] = np.log(a.y / a.pred_noeb)
for s, g in list(a.groupby("split")) + [("ALL", a)]:
    gg = g[g.adj.abs() > 1e-9]
    slope = np.sum(gg.adj * (gg.need - gg.need.mean())) / np.sum(gg.adj ** 2)
    print(f"   {s[:2]:3s} rows with a lane adjustment: {len(gg):5d}/{len(g):5d}  SD(adj)={gg.adj.std() * 100:.3f}%  regression slope of needed-correction on applied-adjustment = {slope:.3f}  corr={np.corrcoef(gg.adj, gg.need)[0, 1]:.3f}")
f4n = tc[(tc.config == "hybrid_no_lane_eb") & (tc.split == "F4_JanAug_SepOct")].copy()
f4n["lane"] = f4n.pickup + ">" + f4n.delivery
g = f4n.groupby("lane")["lerr"]
n_i = g.size(); k = len(n_i); N = n_i.sum()
grand = f4n.lerr.mean()
msb = float((n_i * (g.mean() - grand) ** 2).sum() / (k - 1))
msw = float(((f4n.lerr - g.transform("mean")) ** 2).sum() / (N - k))
n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
tau2 = max(0.0, (msb - msw) / n0)
print(f"   one-way random effects on F4 no-EB residuals: within-lane var={msw:.3e} (SD {np.sqrt(msw) * 100:.3f}%), between-lane var tau^2={tau2:.3e} (SD {np.sqrt(tau2) * 100:.3f}%), lanes={k}, n0={n0:.2f}")
print(f"   implied optimal shrinkage constant k = sigma^2/tau^2 = {msw / tau2 if tau2 > 0 else float('inf'):.1f}  (code hard-codes lane_shrinkage=6.0)")
b = tc[tc.config == "hybrid_no_lane_eb"][["load_id", "split", "pred", "y"]].merge(tc[tc.config == "ridge_tps_no_eb"][["load_id", "split", "pred"]], on=["load_id", "split"], suffixes=("", "_ridge"))
b["adj"] = np.log(b.pred / b.pred_ridge); b["need"] = np.log(b.y / b.pred_ridge)
slope = np.sum((b.adj - b.adj.mean()) * (b.need - b.need.mean())) / np.sum((b.adj - b.adj.mean()) ** 2)
print(f"   same test for the GBDT residual stage (hybrid_no_eb vs ridge_no_eb): SD(adj)={b.adj.std() * 100:.3f}%  slope={slope:.3f}  corr={np.corrcoef(b.adj, b.need)[0, 1]:.3f}")

print("\n" + "=" * 110)
print("9. GUARDRAIL DEMO on the committed validation predictions: is each quote inside the training RPM envelope for its equipment & distance?")
pred = pd.read_csv(f"{SNAP}/validation_predictions.csv")
v = va.merge(pred, on="load_id")
v["pred_rpm"] = v.predicted_rate / v.distance
trc = df[((df.posted_rate / df.distance) > 1.3) & ((df.posted_rate / df.distance) < 3.8)].copy()
trc["rpm"] = trc.posted_rate / trc.distance
flags = []
by_eq = {e: g.sort_values("distance") for e, g in trc.groupby("equipment")}
for r in v.itertuples():
    g = by_eq[r.equipment]
    lo_i, hi_i = np.searchsorted(g.distance.values, [r.distance * 0.9, r.distance * 1.1])
    nb = g.rpm.values[lo_i:hi_i]
    if len(nb) < 30:
        flags.append((r.load_id, "too few neighbours", len(nb), np.nan, np.nan)); continue
    lo, hi = nb.min(), nb.max()
    if r.pred_rpm < lo or r.pred_rpm > hi:
        flags.append((r.load_id, "below envelope" if r.pred_rpm < lo else "above envelope", len(nb), lo, hi))
F = pd.DataFrame(flags, columns=["load_id", "flag", "n_neighbours", "env_lo", "env_hi"]).merge(v[["load_id", "pickup", "delivery", "distance", "equipment", "date", "predicted_rate", "pred_rpm"]], on="load_id")
print(f"flagged {len(F)} of {len(v)} validation quotes ({len(F) / len(v) * 100:.3f}%):")
print(F.round(3).to_string(index=False))

print("\n" + "=" * 110)
print("10. HOW STABLE IS THE MARKET-INDEX FALLBACK FORECASTER 2 MONTHS AHEAD? (fit <= cutoff, score next 2 months)")
daily_all = pd.concat([df[["dt", "date", "market_index"]], va[["dt", "date", "market_index"]]])
act = daily_all.groupby("dt")["market_index"].mean()
for cutoff, a_, b_ in [("2025-04-30", "2025-05-01", "2025-06-30"), ("2025-06-30", "2025-07-01", "2025-08-31"), ("2025-07-31", "2025-08-01", "2025-09-30"), ("2025-08-31", "2025-09-01", "2025-10-31"), ("2025-10-31", "2025-11-01", "2025-12-31")]:
    f = MarketIndexForecaster().fit(daily_all[daily_all.dt <= cutoff])
    tgt = act[a_:b_]
    fc = pd.Series(f.predict(pd.Series(tgt.index)), index=tgt.index)
    e = fc - tgt
    print(f"   fit <= {cutoff} -> {a_[:7]}..{b_[:7]}: index bias={e.mean():+.4f} MAE={e.abs().mean():.4f} max|err|={e.abs().max():.4f}  => approx price impact when fallback is used: bias {e.mean() * 0.2 * 100:+.2f}%, mean |.| {e.abs().mean() * 0.2 * 100:.2f}%, worst day {e.abs().max() * 0.2 * 100:.2f}%")

print("\n" + "=" * 110)
print("11. FROM POINT ESTIMATE TO A QUOTE: asymmetric cost illustration on F4 out-of-time errors (final_hybrid)")
eps = np.log(tst.y / tst.pred).values  # >0: market came in above the model's number
for qn in (0.5, 0.6, 0.7, 0.8, 0.9):
    delta = np.quantile(eps, qn)
    under = eps > delta
    print(f"   quote = model x {np.exp(delta):.4f} (P{int(qn * 100)}): P(market above quote)={under.mean() * 100:5.1f}%  mean shortfall when under={np.mean((np.exp(eps[under] - delta) - 1)) * 100:.2f}%  mean excess when over={np.mean((1 - np.exp(eps[~under] - delta))) * 100:.2f}%")
print("   typical load value in F4: median $%.0f -> 1%% = $%.0f per load" % (tst.y.median(), tst.y.median() * 0.01))
