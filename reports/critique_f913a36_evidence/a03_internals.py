"""Inspect fitted internals of the committed artifact: coefficients, calendar curve, stage-2 time freeze,
geometry extrapolation, city-effect interpolation, quote_signal leak."""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.spatial import ConvexHull, Delaunay

SNAP = sys.argv[1]
OUT = sys.argv[2]
sys.path.insert(0, SNAP)

import joblib  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 400)
warnings.simplefilter("ignore")

tr = pd.read_csv(f"{SNAP}/data/train_test.csv")
va = pd.read_csv(f"{SNAP}/data/validation.csv")
model = joblib.load(f"{SNAP}/models/freight_rate_model.joblib")
fz = model.featurizer_
s1 = model.stage1_


def predict_parts(proc: pd.DataFrame) -> dict[str, np.ndarray]:
    """Replicates HybridFreightRateModel.predict from an already-processed frame, returning the parts."""
    s1_pred, tps_p, tps_d = model._predict_stage1(proc, s1)
    X_te = model._build_tree_matrix(proc, tps_p, tps_d, stage1_pred=s1_pred)
    s2 = np.mean([t.predict(X_te) for t in model.trees_], axis=0)
    lane = np.array([model.lane_eb_map_.get(p, 0.0) for p in zip(proc["pickup"], proc["delivery"])])
    return {"s1": s1_pred, "s2": s2, "lane": lane, "pred": model.smearing_ * np.exp(s1_pred + s2 + lane)}


print("=" * 100)
print("1. STAGE-1 STRUCTURAL COEFFICIENTS (log-rate units)")
n_sp = fz.dist_spline_.transform(np.array([[6.0]])).shape[1]
names = [f"spline_logd_{i}" for i in range(n_sp)] + [
    "1/d", "sqrt(d)", "hav", "log(hav)", "w/1e4", "(w/1e4)^2", "tanh((w-30500)/7000)", "tanh((w-25500)/4500)",
    "tanh((w-35500)/4500)", "w_is_cap", "w_missing", "mi_clean(row)", "mi_daily(day mean)", "flatbed", "reefer",
    "flatbed*logd", "reefer*logd", "dlat", "dlon",
] + [f"dow_{k}" for k in range(1, 7)] + [
    "doy/365 (trend)", "sin(2pi doy/365.25)", "cos(2pi doy/365.25)", "month_prog", "eoq_ramp", "eoq_ramp*flat",
    "eoq_ramp*reef", "is_eoq_month*flat", "is_eoq_month*reef",
]
coef = pd.Series(s1["struct_coef"], index=names)
assert len(names) == len(s1["struct_coef"]), (len(names), len(s1["struct_coef"]))
print(coef.round(6).to_string())
print("intercept:", round(s1["intercept"], 5))

print("\n" + "=" * 100)
print("2. SCALE OF EACH STRUCTURAL COLUMN vs ONE RIDGE ALPHA (effective penalty differs by column scale)")
proc_tr = fz.transform_dataframe(tr)
rpm = tr["posted_rate"] / tr["distance"]
clean = (rpm > 1.30) & (rpm < 3.80)
X = fz.build_structural_matrix(proc_tr[clean.values])
sc = pd.DataFrame({"col_std": X.std(axis=0), "coef": s1["struct_coef"]}, index=names)
sc["effect_std(log)"] = (sc["col_std"] * sc["coef"].abs())
print(sc.round(6).to_string())
print(f"column std ratio max/min = {sc.col_std.max() / sc.col_std[sc.col_std > 0].min():.1f}")
corr = np.corrcoef(X.T)
pairs = []
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        if abs(corr[i, j]) > 0.97:
            pairs.append((names[i], names[j], round(float(corr[i, j]), 4)))
print("column pairs with |corr| > 0.97:", pairs)
print("condition number of standardized structural matrix:", f"{np.linalg.cond((X - X.mean(0)) / X.std(0)):.3e}")

print("\n" + "=" * 100)
print("3. CALENDAR EFFECT IMPLIED BY THE MODEL AT FIXED MARKET INDEX (reference: Lexington->Fort Wayne, 360mi, Dry Van, 32k lb)")
dates = pd.date_range("2025-01-01", "2026-01-14", freq="D")
ref = pd.DataFrame({"pickup": "Lexington", "delivery": "Fort Wayne", "distance": 360.0, "equipment": "Dry Van", "weight": 32000.0, "date": dates.strftime("%Y-%m-%d")})
proc = fz.transform_dataframe(ref)
for c in ("mi_clean", "mi_daily"):
    proc[c] = 1.0
proc["mi_dev"] = 0.0
# also neutralise day-of-week so only the slow calendar terms remain: evaluate every date as if it were a Wednesday
proc_wed = proc.copy(); proc_wed["dow"] = 2
parts = predict_parts(proc_wed)
cal = pd.DataFrame({"date": dates, "s1": parts["s1"], "s2": parts["s2"], "pred": parts["pred"]}).set_index("date")
cal["month"] = cal.index.to_period("M").astype(str)
m = cal.groupby("month").agg(pred_mean=("pred", "mean"), s1_mean=("s1", "mean"), s2_mean=("s2", "mean"), pred_first=("pred", "first"), pred_last=("pred", "last"))
m["pred_vs_oct_pct"] = (m["pred_mean"] / m.loc["2025-10", "pred_mean"] - 1) * 100
m["s2_pct"] = (np.exp(m["s2_mean"]) - 1) * 100
print(m.round(4).to_string())
print("\nfitted range Jan-Oct of the calendar level: min=%.2f max=%.2f | Nov mean=%.2f Dec mean=%.2f Dec31=%.2f" % (
    cal.loc[:"2025-10-31", "pred"].min(), cal.loc[:"2025-10-31", "pred"].max(), cal.loc["2025-11", "pred"].mean(), cal.loc["2025-12", "pred"].mean(), cal.loc["2025-12-31", "pred"]))
print("year-boundary cliff (same load, same market index, same weekday):")
print(cal.loc["2025-12-27":"2026-01-06", ["s1", "s2", "pred"]].round(4).to_string())
jump = cal.loc["2026-01-01", "pred"] / cal.loc["2025-12-31", "pred"] - 1
print(f"Dec 31 -> Jan 1 change: {jump * 100:+.2f}%  (s1 {cal.loc['2026-01-01', 's1'] - cal.loc['2025-12-31', 's1']:+.4f} log, s2 {cal.loc['2026-01-01', 's2'] - cal.loc['2025-12-31', 's2']:+.4f} log)")
for eoq_m in ("2025-03", "2025-06", "2025-09", "2025-12"):
    blk = cal.loc[eoq_m, "pred"]
    nxt = cal.loc[(pd.Period(eoq_m) + 1).strftime("%Y-%m"), "pred"]
    print(f"   {eoq_m}: first day {blk.iloc[0]:.2f} -> last day {blk.iloc[-1]:.2f} ({(blk.iloc[-1] / blk.iloc[0] - 1) * 100:+.2f}%), next-month day 1 {nxt.iloc[0]:.2f} ({(nxt.iloc[0] / blk.iloc[-1] - 1) * 100:+.2f}%)")
for norm_m in ("2025-02", "2025-05", "2025-08", "2025-11"):
    blk = cal.loc[norm_m, "pred"]
    print(f"   {norm_m} (non-EOQ): first day {blk.iloc[0]:.2f} -> last day {blk.iloc[-1]:.2f} ({(blk.iloc[-1] / blk.iloc[0] - 1) * 100:+.2f}%)")
cal.to_csv(f"{OUT}/calendar_curve.csv")

# Empirical check of the EOQ pattern in the raw training data: de-meaned log RPM by third of month, EOQ vs non-EOQ months
t = tr[clean.values].copy()
t["dt"] = pd.to_datetime(t["date"])
t["lrpm"] = np.log(t["posted_rate"] / t["distance"])
t["month"] = t.dt.dt.month
t["third"] = pd.cut((t.dt.dt.day - 1) / (t.dt.dt.days_in_month - 1), [-0.01, 1 / 3, 2 / 3, 1.0], labels=["early", "mid", "late"])
# crude adjustment for market index & equipment via stage-1-free regression: residualise on market_index (daily mean), equipment, log distance
t["mi_day"] = t.groupby("dt")["market_index"].transform("mean")
A = np.column_stack([np.ones(len(t)), t["mi_day"], np.log(t["distance"]), 1 / t["distance"], (t.equipment == "Flatbed"), (t.equipment == "Reefer")]).astype(float)
beta, *_ = np.linalg.lstsq(A, t["lrpm"].values, rcond=None)
t["res"] = t["lrpm"].values - A @ beta
piv = t.pivot_table(index="month", columns="third", values="res", aggfunc="mean", observed=True) * 100
piv["late_minus_early"] = piv["late"] - piv["early"]
print("\nraw-data check: mean residual log-RPM (%) by third of month after removing market_index/distance/equipment:")
print(piv.round(3).to_string())
by_eq = t[t.month.isin([3, 6, 9])].pivot_table(index="equipment", columns="third", values="res", aggfunc="mean", observed=True) * 100
by_eq["late_minus_early"] = by_eq["late"] - by_eq["early"]
print("EOQ months (Mar/Jun/Sep) by equipment:")
print(by_eq.round(3).to_string())

print("\n" + "=" * 100)
print("4. STAGE-2 (GBDT) TIME FREEZE: trees see doy<=304 in training, every Nov-Dec row has doy>=305")
proc_va = fz.transform_dataframe(va)
p_va = predict_parts(proc_va)
proc_trc = proc_tr[clean.values].reset_index(drop=True)
p_tr = predict_parts(proc_trc)
print("stage-2 contribution on TRAIN rows (in-sample), mean % by month:", pd.Series((np.exp(p_tr["s2"]) - 1) * 100).groupby(proc_trc["month"].values).mean().round(3).to_dict())
print("stage-2 contribution on TRAIN rows std (log):", round(float(np.std(p_tr["s2"])), 5), "| abs mean:", round(float(np.mean(np.abs(p_tr["s2"]))), 5))
print("stage-2 contribution on VALIDATION rows: mean %% = %.3f, by month %s, std(log)=%.5f" % (
    (np.exp(p_va["s2"]) - 1).mean() * 100, pd.Series((np.exp(p_va["s2"]) - 1) * 100).groupby(proc_va["month"].values).mean().round(3).to_dict(), np.std(p_va["s2"])))
# partial dependence of stage 2 on doy, evaluated on a fixed sample of validation rows
rng = np.random.RandomState(1)
samp = proc_va.iloc[rng.choice(len(proc_va), 3000, replace=False)].copy()
s1_fixed, tp, td = model._predict_stage1(samp, s1)
pd_rows = []
for d in [5, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 275, 285, 295, 300, 304, 320, 340, 365]:
    q = samp.copy(); q["doy"] = float(d)
    Xq = model._build_tree_matrix(q, tp, td, stage1_pred=s1_fixed)
    pd_rows.append((d, float(np.mean([t_.predict(Xq) for t_ in model.trees_], axis=0).mean())))
pdp = pd.DataFrame(pd_rows, columns=["doy", "mean_s2_log"]).set_index("doy")
pdp["pct"] = (np.exp(pdp["mean_s2_log"]) - 1) * 100
print("partial dependence of stage-2 on doy (other features = validation sample, stage-1 held fixed):")
print(pdp.round(4).T.to_string())
inr = pdp.loc[:304, "pct"]
print(f"range of doy partial effect inside training window: {inr.min():+.3f}% .. {inr.max():+.3f}% (spread {inr.max() - inr.min():.3f} pp); value frozen for all Nov-Dec rows: {pdp.loc[365, 'pct']:+.3f}% ; average over Jan-Oct grid: {inr.mean():+.3f}%")
# permutation-style importance of each tree feature for stage-2 output variance on validation rows
tree_names = ["distance", "log_d", "hav", "circuity", "p_lat", "p_lon", "d_lat", "d_lon", "mid_lat", "mid_lon", "dlat", "dlon", "sin_b", "cos_b", "w_clean", "w_missing", "w_is_cap", "mi_clean", "mi_daily", "mi_dev", "flat", "reef", "dow", "dom", "doy", "month_prog", "eoq_ramp", "tps_p", "tps_d", "stage1_pred"]
Xs = model._build_tree_matrix(samp, tp, td, stage1_pred=s1_fixed)
base_s2 = np.mean([t_.predict(Xs) for t_ in model.trees_], axis=0)
imp = {}
for j, nm in enumerate(tree_names):
    Xp = Xs.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
    imp[nm] = float(np.sqrt(np.mean((np.mean([t_.predict(Xp) for t_ in model.trees_], axis=0) - base_s2) ** 2)))
print("stage-2 sensitivity to permuting each feature (RMS change in log-pred, x100 = %):")
print((pd.Series(imp).sort_values(ascending=False) * 100).round(4).to_string())
print("validation log-pred decomposition: std(s1)=%.4f std(s2)=%.5f std(lane)=%.5f" % (np.std(p_va["s1"]), np.std(p_va["s2"]), np.std(p_va["lane"])))
print("mean |s2| on validation = %.3f%%, mean |lane adj| on validation rows with a known lane = %.3f%% (share of rows with lane adj: %.1f%%)" % (
    np.mean(np.abs(p_va["s2"])) * 100, np.mean(np.abs(p_va["lane"][p_va["lane"] != 0])) * 100, np.mean(p_va["lane"] != 0) * 100))

print("\n" + "=" * 100)
print("5. GEOMETRY EXTRAPOLATION: Allentown<->New York (haversine 0.9 mi, distance 70)")
odd = proc_va[proc_va["hav"] < 5].copy()
Xo = fz.build_structural_matrix(odd)
contrib = pd.DataFrame(Xo * s1["struct_coef"], columns=names, index=odd["load_id"])
typ = proc_va[(proc_va["distance"] <= 80) & (proc_va["hav"] > 30)]
Xt = fz.build_structural_matrix(typ)
ctyp = pd.Series((Xt * s1["struct_coef"]).mean(axis=0), index=names)
show = ["hav", "log(hav)", "1/d", "sqrt(d)", "dlat", "dlon"]
print("stage-1 contribution (log units) of geometry terms, odd rows vs typical 70-80mi rows (hav>30):")
print(pd.concat([contrib[show].T, ctyp[show].rename("typical_70-80mi")], axis=1).round(4).to_string())
print("sum of spline terms: odd=%s typical=%.4f" % (contrib[[n for n in names if n.startswith('spline')]].sum(axis=1).round(4).tolist(), ctyp[[n for n in names if n.startswith('spline')]].sum()))
po = predict_parts(odd)
print("odd rows: s1=%s s2=%s lane=%s pred=%s" % (np.round(po["s1"], 4), np.round(po["s2"], 4), np.round(po["lane"], 4), np.round(po["pred"], 2)))
fix = odd.copy(); fix["hav"] = fix["distance"] / 1.18; fix["hav_safe"] = fix["hav"]; fix["circuity"] = 1.18
pf = predict_parts(fix)
print("same rows if hav were distance/1.18 (typical circuity): pred=%s  -> committed quote is %s%% of that" % (np.round(pf["pred"], 2), np.round(po["pred"] / pf["pred"] * 100, 1)))
tr_ref = tr[clean.values & (tr["distance"] <= 75).values]
print("train loads with distance<=75: n=%d posted_rate median=$%.2f p5=$%.2f p95=$%.2f (Dry Van only median=$%.2f)" % (
    len(tr_ref), tr_ref.posted_rate.median(), tr_ref.posted_rate.quantile(.05), tr_ref.posted_rate.quantile(.95), tr_ref[tr_ref.equipment == "Dry Van"].posted_rate.median()))
top = proc_va.assign(pred=p_va["pred"]).assign(pred_rpm=lambda d: d["pred"] / d["distance"]).nlargest(6, "pred_rpm")
print("highest predicted RPM rows in validation (band upper edge is 3.80):")
print(top[["load_id", "pickup", "delivery", "distance", "equipment", "w_clean", "date", "mi_clean", "pred", "pred_rpm"]].round(3).to_string())
print("validation rows with predicted RPM > 3.5:", int((p_va["pred"] / proc_va["distance"].values > 3.5).sum()), "| > 3.65 (within ~4% of the 3.80 cut):", int((p_va["pred"] / proc_va["distance"].values > 3.65).sum()))

print("\n" + "=" * 100)
print("6. CITY FIXED EFFECTS: leave-one-city-out TPS interpolation (the 95.4% / 97.6% claim) and extrapolation risk")
cities = sorted(s1["p_fe_map"])
xy_all = pd.read_csv(f"{OUT}/city_xy.csv", index_col=0)
XY = np.column_stack([xy_all.loc[cities, "lat"].values, xy_all.loc[cities, "lon"].values * 0.81])
hull = ConvexHull(XY)
on_hull = np.zeros(len(cities), bool); on_hull[hull.vertices] = True


def nn_miles(i: int, others: np.ndarray) -> float:
    lat1, lon1 = XY[i, 0], XY[i, 1] / 0.81
    lat2, lon2 = XY[others, 0], XY[others, 1] / 0.81
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin(np.radians(lat2 - lat1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return float((2 * 3958.8 * np.arcsin(np.sqrt(a))).min())


rows = []
for kind, fe_map in (("pickup", s1["p_fe_map"]), ("delivery", s1["d_fe_map"])):
    fe = np.array([fe_map[c] for c in cities])
    loo = np.zeros(len(cities))
    for i in range(len(cities)):
        o = np.arange(len(cities)) != i
        loo[i] = RBFInterpolator(XY[o], fe[o], kernel="thin_plate_spline", smoothing=model.tps_smoothing)(XY[[i]])[0]
    r2 = 1 - np.sum((fe - loo) ** 2) / np.sum((fe - fe.mean()) ** 2)
    print(f"[{kind}] leave-one-city-out R2 of TPS on fitted FEs = {r2:.4f}; RMSE={np.sqrt(np.mean((fe - loo) ** 2)) * 100:.3f}% ; max |err|={np.max(np.abs(fe - loo)) * 100:.3f}%")
    for i, c in enumerate(cities):
        rows.append((kind, c, fe[i], loo[i], fe[i] - loo[i], on_hull[i], nn_miles(i, np.arange(len(cities)) != i)))
loo_df = pd.DataFrame(rows, columns=["kind", "city", "fe", "loo_pred", "err", "on_hull", "nn_mi"])
loo_df["abs_err_pct"] = loo_df["err"].abs() * 100
print("LOO |error| (%) by hull-vertex status:")
print(loo_df.groupby(["kind", "on_hull"])["abs_err_pct"].agg(["count", "mean", "median", "max"]).round(3).to_string())
print("LOO |error| (%) by nearest-neighbour distance bucket:")
print(loo_df.groupby([pd.cut(loo_df.nn_mi, [0, 60, 100, 150, 400])], observed=True)["abs_err_pct"].agg(["count", "mean", "median", "max"]).round(3).to_string())
print("worst 8 LOO cities (pickup FE):")
print(loo_df[loo_df.kind == "pickup"].nlargest(8, "abs_err_pct")[["city", "fe", "loo_pred", "err", "on_hull", "nn_mi"]].round(4).to_string())
print("hull-vertex training cities:", [cities[i] for i in hull.vertices])

tri = Delaunay(XY)
unseen = sorted((set(va.pickup) | set(va.delivery)) - set(cities))
print("\nthe 8 real unseen validation cities: inside hull of training cities? / TPS-interpolated effects:")
for c in unseen:
    pt = np.array([[xy_all.loc[c, "lat"], xy_all.loc[c, "lon"] * 0.81]])
    inside = bool(tri.find_simplex(pt)[0] >= 0)
    lat1, lon1 = xy_all.loc[c, "lat"], xy_all.loc[c, "lon"]
    p1, p2 = np.radians(lat1), np.radians(XY[:, 0])
    a = np.sin(np.radians(XY[:, 0] - lat1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(XY[:, 1] / 0.81 - lon1) / 2) ** 2
    dist = 2 * 3958.8 * np.arcsin(np.sqrt(a))
    j = np.argsort(dist)[:3]
    tp_ = float(s1["tps_p"](pt)[0]); td_ = float(s1["tps_d"](pt)[0])
    nb = ", ".join(f"{cities[k]}({s1['p_fe_map'][cities[k]] * 100:+.2f}%)" for k in j)
    print(f"   {c:11s} inside_hull={inside!s:5s} nn={dist.min():5.0f}mi  TPS pickup={tp_ * 100:+.2f}% delivery={td_ * 100:+.2f}% | 3 nearest train FEs: {nb}")
print("training FE range: pickup %.2f%% .. %.2f%%" % (min(s1["p_fe_map"].values()) * 100, max(s1["p_fe_map"].values()) * 100))

held = ["Baltimore", "Buffalo", "Dallas", "Fresno", "Madison", "New Orleans", "Phoenix", "Savannah"]
rest = [c for c in cities if c not in held]
XYr = np.column_stack([xy_all.loc[rest, "lat"].values, xy_all.loc[rest, "lon"].values * 0.81])
trir = Delaunay(XYr)
print("\nthe 8 hand-picked holdout cities in train.py: inside hull of the remaining 56? nearest remaining city:")
for c in held:
    pt = np.array([[xy_all.loc[c, "lat"], xy_all.loc[c, "lon"] * 0.81]])
    lat1, lon1 = xy_all.loc[c, "lat"], xy_all.loc[c, "lon"]
    p1, p2 = np.radians(lat1), np.radians(XYr[:, 0])
    a = np.sin(np.radians(XYr[:, 0] - lat1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(XYr[:, 1] / 0.81 - lon1) / 2) ** 2
    dist = 2 * 3958.8 * np.arcsin(np.sqrt(a))
    print(f"   {c:11s} inside_hull={bool(trir.find_simplex(pt)[0] >= 0)!s:5s} nn={dist.min():5.0f}mi ({rest[int(np.argmin(dist))]})")

print("\n" + "=" * 100)
print("7. quote_signal IS A FUNCTION OF THE (CLEAN) RATE -> label leak; can it recover corrupted labels?")
t = tr.copy()
t["dt"] = pd.to_datetime(t["date"]); t["month"] = t.dt.dt.month
t["rpm"] = t["posted_rate"] / t["distance"]
t["clean"] = clean.values
t["model_rpm"] = model.predict(tr) / tr["distance"].values
for mth, g in t.groupby("month"):
    gc = g[g.clean]
    b, a = np.polyfit(gc["rpm"], gc["quote_signal"], 1)
    resid_sd = float(np.std(gc["quote_signal"] - (a + b * gc["rpm"])))
    gx = g[~g.clean]
    if abs(b) > 0.05:
        implied = (gx["quote_signal"] - a) / b
        ratio = implied / gx["model_rpm"]
        msg = f"corrupted rows n={len(gx)}: quote_signal-implied rpm / model rpm median={ratio.median():.3f} (p5={ratio.quantile(.05):.3f}, p95={ratio.quantile(.95):.3f}); reported rpm / model rpm median={(gx['rpm'] / gx['model_rpm']).median():.3f}"
    else:
        msg = "no relationship this month"
    print(f"   month {mth:2d}: quote_signal = {a:.3f} {b:+.3f}*rpm, resid sd={resid_sd:.4f}, r={gc['quote_signal'].corr(gc['rpm']):+.4f} | {msg}")
tc = t[t.clean]
print("corr(quote_signal, rpm) pooled over all months, clean rows: %.3f ; raw rows incl. corrupted: %.3f" % (tc["quote_signal"].corr(tc["rpm"]), t["quote_signal"].corr(t["rpm"])))
print("monthly corr on RAW rows (what the report quoted):", t.groupby("month").apply(lambda g: round(g["quote_signal"].corr(g["rpm"]), 3), include_groups=False).to_dict())
