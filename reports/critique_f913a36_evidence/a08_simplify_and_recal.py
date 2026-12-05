"""(1) Can a properly-regularised structural model match the hybrid? (2) Does online level recalibration remove
the horizon bias? (3) Group-conditional interval widths."""
from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd

from review_statistics import conformal_cutoff, paired_day_bootstrap

SNAP = sys.argv[1]
OUT = sys.argv[2]
sys.path.insert(0, SNAP)

from src.model import HybridFreightRateModel  # noqa: E402

warnings.simplefilter("ignore")
pd.set_option("display.width", 220)

df = pd.read_csv(f"{SNAP}/data/train_test.csv")
df["dt"] = pd.to_datetime(df["date"])
RPM = df["posted_rate"] / df["distance"]
df["clean"] = (RPM > 1.30) & (RPM < 3.80)
FOLDS = [("F1", "2025-04-30", "2025-05-01", "2025-06-30"), ("F2", "2025-06-30", "2025-07-01", "2025-08-31"), ("F3", "2025-07-31", "2025-08-01", "2025-09-30"), ("F4", "2025-08-31", "2025-09-01", "2025-10-31")]

print("=" * 100)
print("1. STRUCTURAL MODEL WITH BETTER REGULARISATION vs HYBRID (4 temporal folds, their protocol)")
store = {}


def run(label: str, kwargs: dict) -> None:
    t0 = time.time()
    rm, mp, bias, short, rest_ = [], [], [], [], []
    fit_s = 0.0
    for name, tr_end, a, b in FOLDS:
        f_tr = df[df.dt <= tr_end]
        f_te = df[(df.dt >= a) & (df.dt <= b) & df.clean]
        t1 = time.time()
        mdl = HybridFreightRateModel(**kwargs).fit(f_tr)
        fit_s += time.time() - t1
        pr = mdl.predict(f_te)
        y = f_te.posted_rate.values
        ape = np.abs(pr / y - 1) * 100
        rm.append(float(np.sqrt(np.mean((y - pr) ** 2)))); mp.append(float(ape.mean())); bias.append(float(np.mean(pr / y - 1) * 100))
        s = (f_te.distance < 300).values
        short.append(float(ape[s].mean())); rest_.append(float(ape[~s].mean()))
        store[(label, name)] = pd.Series(pr, index=f_te.load_id.values)
    print(f"{label:38s} mean RMSE=${np.mean(rm):6.2f} MAPE={np.mean(mp):.4f}% folds={np.round(rm, 2)} bias={np.round(bias, 2)} | MAPE d<300mi={np.mean(short):.3f}% d>=300mi={np.mean(rest_):.3f}% | fit {fit_s:.1f}s total ({time.time() - t0:.0f}s wall)", flush=True)


run("ridge a=1.0 k=6 (as committed)", dict(model_type="ridge"))
run("ridge a=0.1 k=6", dict(model_type="ridge", ridge_alpha=0.1))
run("ridge a=0.1 k=3", dict(model_type="ridge", ridge_alpha=0.1, lane_shrinkage=3.0))
run("ridge a=0.1 k=2", dict(model_type="ridge", ridge_alpha=0.1, lane_shrinkage=2.0))
run("ridge a=0.03 k=3", dict(model_type="ridge", ridge_alpha=0.03, lane_shrinkage=3.0))
run("HYBRID a=1.0 k=6 (as committed)", dict(model_type="hybrid"))
run("HYBRID a=0.1 k=6", dict(model_type="hybrid", ridge_alpha=0.1))
run("HYBRID a=0.1 k=3", dict(model_type="hybrid", ridge_alpha=0.1, lane_shrinkage=3.0))

# paired comparison: tuned ridge vs committed hybrid
y_all = df.set_index("load_id")["posted_rate"]
dts = df.set_index("load_id")["dt"]
for a_lbl, b_lbl in (("ridge a=0.1 k=3", "HYBRID a=1.0 k=6 (as committed)"), ("HYBRID a=0.1 k=3", "HYBRID a=1.0 k=6 (as committed)")):
    blocks = []
    for name, *_ in FOLDS:
        pa, pb = store[(a_lbl, name)], store[(b_lbl, name)]
        y = y_all.loc[pa.index].values
        d = pd.DataFrame({"dt": dts.loc[pa.index].values, "sa": (pa.values - y) ** 2, "sb": (pb.values - y) ** 2})
        day_totals = d.groupby("dt").agg(n=("sa", "size"), se1=("sa", "sum"), se0=("sb", "sum")).reset_index()
        blocks.append(day_totals.assign(split=name))
    diffs, _ = paired_day_bootstrap(pd.concat(blocks))
    print(f"   paired day-block bootstrap: [{a_lbl}] minus [{b_lbl}] = ${diffs.mean():+.2f} [95% CI {np.quantile(diffs, .025):+.2f}, {np.quantile(diffs, .975):+.2f}]")

print("\n" + "=" * 100)
print("2. ONLINE LEVEL RECALIBRATION: correct today's quotes by the mean log-residual of recent realised loads")
cv = pd.read_csv(f"{OUT}/cv_rows.csv")
fh = cv[(cv.config == "final_hybrid") & cv.split.str.startswith("F")].merge(df[["load_id", "dt"]], on="load_id")
fh["res"] = np.log(fh.y / fh.pred)
for window, lag, lbl in ((7, 1, "trailing 7 days, labels known next day"), (14, 1, "trailing 14 days, labels known next day"), (7, 3, "trailing 7 days, labels lag 3 days"), (14, 7, "trailing 14 days, labels lag 7 days")):
    out = []
    for s, g in fh.groupby("split"):
        daily = g.groupby("dt")["res"].agg(["sum", "count"]).sort_index()
        days = daily.index
        corr = {}
        for d in days:
            lo, hi = d - pd.Timedelta(days=lag + window - 1), d - pd.Timedelta(days=lag)
            w = daily.loc[(days >= lo) & (days <= hi)]
            corr[d] = w["sum"].sum() / w["count"].sum() if w["count"].sum() >= 200 else 0.0
        adj = g.pred * np.exp(g.dt.map(corr).values)
        out.append((s[:2], np.mean(g.pred / g.y - 1) * 100, np.mean(adj / g.y - 1) * 100, np.mean(np.abs(g.pred / g.y - 1)) * 100, np.mean(np.abs(adj / g.y - 1)) * 100, np.sqrt(np.mean((g.pred - g.y) ** 2)), np.sqrt(np.mean((adj - g.y) ** 2))))
    t = pd.DataFrame(out, columns=["fold", "bias_before", "bias_after", "MAPE_before", "MAPE_after", "RMSE_before", "RMSE_after"]).set_index("fold")
    print(f"-- {lbl} --")
    print(t.round(3).to_string())
    print(f"   mean |bias|: {t.bias_before.abs().mean():.3f}% -> {t.bias_after.abs().mean():.3f}% ; mean MAPE {t.MAPE_before.mean():.4f}% -> {t.MAPE_after.mean():.4f}% ; mean RMSE ${t.RMSE_before.mean():.2f} -> ${t.RMSE_after.mean():.2f}")
# second-month-only view (where the drift lives)
g2 = []
for s, g in fh.groupby("split"):
    first = g.dt.min()
    g2.append(g[g.dt >= first + pd.Timedelta(days=30)].assign(split=s))
g2 = pd.concat(g2)
print("second month after cutoff, as committed: bias by fold %s ; MAPE %s" % (g2.groupby("split").apply(lambda g: round(float(np.mean(g.pred / g.y - 1) * 100), 3), include_groups=False).to_dict(), g2.groupby("split").apply(lambda g: round(float(np.mean(np.abs(g.pred / g.y - 1)) * 100), 3), include_groups=False).to_dict()))

print("\n" + "=" * 100)
print("3. PORTFOLIO VIEW: noise averages out across the book, bias does not")
va_pred = pd.read_csv(f"{SNAP}/validation_predictions.csv")
book = va_pred.predicted_rate.sum()
print(f"sum of the 12,000 validation quotes = ${book:,.0f} (mean ${va_pred.predicted_rate.mean():,.2f})")
sigma = 0.0157
noise_total = sigma * np.sqrt(np.sum(va_pred.predicted_rate ** 2))
print(f"random noise (sigma 1.57% per load) on the book total: 1 SD = ${noise_total:,.0f} = {noise_total / book * 100:.3f}% of the book")
for b in (0.15, 0.3, 0.6, 0.9):
    print(f"   a systematic level error of {b:.2f}% = ${book * b / 100:,.0f} on the same book ({book * b / 100 / noise_total:.0f}x the noise SD)")

print("\n" + "=" * 100)
print("4. GROUP-CONDITIONAL (MONDRIAN) CONFORMAL HALF-WIDTHS from out-of-time residuals (F1+F2 calibrate, F4 test)")
fhm = fh.merge(df[["load_id", "weight", "pickup", "delivery"]], on="load_id")
fhm["absle"] = np.abs(np.log(fhm.pred / fhm.y))
fhm["tier"] = np.where(fhm.weight.isna(), "weight missing", "standard")
cal = fhm[fhm.split.isin(["F1_JanApr_MayJun", "F2_JanJun_JulAug"])]
tst = fhm[fhm.split == "F4_JanAug_SepOct"]
for tier in ("standard", "weight missing"):
    c, t = cal[cal.tier == tier], tst[tst.tier == tier]
    for nom in (0.8, 0.9):
        q = conformal_cutoff(c.absle, nom)
        print(f"   tier={tier:15s} nominal {nom:.0%}: half-width +/-{(np.exp(q) - 1) * 100:.2f}%  coverage on F4 = {np.mean(t.absle <= q) * 100:.1f}%  (cal n={len(c)}, test n={len(t)})")
st = cv[(cv.config == "final_hybrid") & cv.split.str.startswith("ST_") & (cv.unseen_city == True)].copy()  # noqa: E712
st["absle"] = np.abs(np.log(st.pred / st.y))
# The legacy design pooled the same evaluation dates from different fitted models.
legacy_cal = st[st.split.isin(["ST_rand1", "ST_rand2", "ST_rand3"])]
for name in ["ST_orig", "ST_hull_edge", "ST_rand4", "ST_rand5"]:
    test_ids = set(st.loc[st.split.eq(name), "load_id"])
    shared = len(test_ids.intersection(legacy_cal.load_id))
    print(f"   legacy overlap with {name}: {shared}/{len(test_ids)} test IDs also used for calibration")

# All eight cities were excluded when fitting this single artifact through August.
# Fix the alphabetical 4/4 split and discard lanes touching both groups.
held = st.loc[st.split.eq("ST_orig")].merge(df[["load_id", "dt", "pickup", "delivery"]], validate="one_to_one")
cal_cities = {"Baltimore", "Buffalo", "Dallas", "Fresno"}
test_cities = {"Madison", "New Orleans", "Phoenix", "Savannah"}
touches_cal = held.pickup.isin(cal_cities) | held.delivery.isin(cal_cities)
touches_test = held.pickup.isin(test_cities) | held.delivery.isin(test_cities)
c = held.loc[held.dt.dt.month.eq(9) & touches_cal & ~touches_test]
t = held.loc[held.dt.dt.month.eq(10) & touches_test & ~touches_cal]
assert c.dt.max() < t.dt.min() and set(c.load_id).isdisjoint(t.load_id)
for nom in (0.8, 0.9):
    q = conformal_cutoff(c.absle, nom)
    covered = int(t.absle.le(q).sum())
    print(f"   tier=new city nominal {nom:.0%}: upper width {(np.exp(q) - 1) * 100:.2f}%  coverage {covered}/{len(t)} = {covered / len(t):.1%} (September cal n={len(c)}, October test n={len(t)})")
