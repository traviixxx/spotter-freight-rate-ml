"""Artifact / reproducibility / serving-behaviour checks against the f913a36 snapshot."""
from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd

SNAP = sys.argv[1]
sys.path.insert(0, SNAP)

import joblib  # noqa: E402

from src.model import HybridFreightRateModel  # noqa: E402

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)

tr = pd.read_csv(f"{SNAP}/data/train_test.csv")
va = pd.read_csv(f"{SNAP}/data/validation.csv")
dec = pd.read_csv(f"{SNAP}/data/december_chart_inputs.csv")
committed = pd.read_csv(f"{SNAP}/validation_predictions.csv")

print("=" * 100)
print("A. LOAD COMMITTED ARTIFACT")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    model = joblib.load(f"{SNAP}/models/freight_rate_model.joblib")
    print("warnings on load:", [str(x.message)[:160] for x in w])
print("type:", type(model).__name__, "| model_type:", model.model_type)
print("n_raw_train_:", model.n_raw_train_, "n_clean_train_:", model.n_clean_train_, "dropped:", model.n_raw_train_ - model.n_clean_train_)
print("smearing_:", repr(model.smearing_))
print("lane_eb_map_ size:", len(model.lane_eb_map_))
eb = pd.Series(model.lane_eb_map_)
print("lane EB adj (log units) quantiles:", eb.quantile([0, .01, .05, .25, .5, .75, .95, .99, 1]).round(5).to_dict(), " std=", round(eb.std(), 5))
print("attrs stored on model:", sorted(k for k in vars(model) if k.endswith("_")))
print("attrs stored on featurizer:", sorted(k for k in vars(model.featurizer_) if k.endswith("_")))
print("stage1 keys:", list(model.stage1_.keys()))
pfe = pd.Series(model.stage1_["p_fe_map"]); dfe = pd.Series(model.stage1_["d_fe_map"])
print(f"pickup FE (log): std={pfe.std():.4f} min={pfe.min():.4f} max={pfe.max():.4f} | delivery FE: std={dfe.std():.4f} min={dfe.min():.4f} max={dfe.max():.4f}")
print("corr(pickup FE, delivery FE) across cities:", round(pfe.corr(dfe), 3))

print("\n" + "=" * 100)
print("B. COMMITTED PREDICTIONS == ARTIFACT PREDICTIONS ?")
p_art = model.predict(va)
m = committed.set_index("load_id").loc[va["load_id"], "predicted_rate"].values
print("max |artifact - committed csv| =", float(np.max(np.abs(np.round(p_art, 2) - m))))
p_dec_art = model.predict(dec)
print("max |artifact - committed december| =", float(np.max(np.abs(np.round(p_dec_art, 2) - dec["predicted_rate"].values))))

print("\n" + "=" * 100)
print("C. RETRAIN FROM SCRATCH (same code) -> SAME PREDICTIONS ?")
t0 = time.time()
m2 = HybridFreightRateModel(model_type="hybrid").fit(tr)
print(f"fit time {time.time() - t0:.1f}s; n_clean={m2.n_clean_train_}; smearing={m2.smearing_!r}")
p_re = m2.predict(va)
d = np.abs(p_re - p_art)
print(f"retrain vs artifact: max abs diff=${d.max():.6f}; rows differing after rounding to cents: {int((np.round(p_re, 2) != np.round(p_art, 2)).sum())} / {len(d)}")
t0 = time.time()
m3 = HybridFreightRateModel(model_type="hybrid").fit(tr.sample(frac=1.0, random_state=7).reset_index(drop=True))
p_sh = m3.predict(va)
rel = (p_sh / p_art - 1) * 100
print(f"retrain on ROW-SHUFFLED train (same rows): mean abs rel diff={np.mean(np.abs(rel)):.4f}% p99={np.quantile(np.abs(rel), .99):.4f}% max={np.max(np.abs(rel)):.4f}%  ({time.time() - t0:.1f}s)")

print("\n" + "=" * 100)
print("D. PREDICTION SANITY ON VALIDATION")
va["pred"] = p_art
va["pred_rpm"] = va["pred"] / va["distance"]
print("pred_rpm quantiles:", va["pred_rpm"].quantile([0, .001, .01, .5, .99, .999, 1]).round(3).to_dict())
print("pred_rpm outside the training outlier band (1.30, 3.80):", int(((va.pred_rpm <= 1.30) | (va.pred_rpm >= 3.80)).sum()))
train_c = set(tr.pickup) | set(tr.delivery)
va["unseen"] = ~va.pickup.isin(train_c) | ~va.delivery.isin(train_c)
proc = model.featurizer_.transform_dataframe(va)
va["hav"] = proc["hav"].values
va["circuity"] = proc["circuity"].values
print("\nvalidation rows with haversine < 10 mi or circuity > 5:")
odd = va[(va.hav < 10) | (va.circuity > 5)]
print(odd[["load_id", "pickup", "delivery", "distance", "hav", "circuity", "equipment", "weight", "market_index", "pred", "pred_rpm", "unseen"]].round(3).to_string())
tr_proc = model.featurizer_.transform_dataframe(tr)
print("\ntrain hav min:", round(tr_proc.hav.min(), 2), " train circuity max:", round(tr_proc.circuity.max(), 2), " n train rows hav<10:", int((tr_proc.hav < 10).sum()))
print("train rows with distance<=80 by hav bucket (rpm median) for reference:")
ref = tr.assign(hav=tr_proc.hav.values, rpm=tr.posted_rate / tr.distance)
ref = ref[(ref.rpm > 1.3) & (ref.rpm < 3.8) & (ref.distance <= 80)]
print(ref.groupby(pd.cut(ref.hav, [0, 10, 30, 50, 80]), observed=True)["rpm"].agg(["count", "median", "min", "max"]).round(3).to_string())
print("\npred_rpm for short-haul (distance<=80) validation rows, seen vs unseen-city:")
sh = va[va.distance <= 80]
print(sh.groupby("unseen")["pred_rpm"].agg(["count", "median", "min", "max"]).round(3).to_string())
print("\nmean predicted rpm by unseen city (val) vs all seen-city loads of similar distance is not comparable directly; printing counts & mean pred_rpm:")
for c in sorted((set(va.pickup) | set(va.delivery)) - train_c):
    mm = va.pickup.eq(c) | va.delivery.eq(c)
    print(f"   {c:12s} n={int(mm.sum()):4d} mean pred_rpm={va.loc[mm, 'pred_rpm'].mean():.3f}")
print("   seen-only     n=%d mean pred_rpm=%.3f" % (int((~va.unseen).sum()), va.loc[~va.unseen, "pred_rpm"].mean()))

print("\n" + "=" * 100)
print("E. MARKET INDEX FORECASTER vs ACTUAL NOV-DEC (validation.csv features)")
va["dt"] = pd.to_datetime(va["date"])
act = va.groupby("dt")["market_index"].mean()
fc = pd.Series(model.featurizer_.mi_forecaster_.predict(pd.Series(act.index)), index=act.index)
err = fc - act
print(f"Nov-Dec daily: actual mean={act.mean():.4f}  forecast mean={fc.mean():.4f}  bias={err.mean():+.4f}  MAE={err.abs().mean():.4f}  RMSE={np.sqrt((err ** 2).mean()):.4f}  max|err|={err.abs().max():.4f}")
for mth in (11, 12):
    e = err[err.index.month == mth]
    print(f"   month {mth}: actual={act[act.index.month == mth].mean():.4f} forecast={fc[fc.index.month == mth].mean():.4f} bias={e.mean():+.4f} MAE={e.abs().mean():.4f}")
# in-sample fit quality of the forecaster for context
tr["dt"] = pd.to_datetime(tr["date"])
act_tr = tr.groupby("dt")["market_index"].mean()
fc_tr = pd.Series(model.featurizer_.mi_forecaster_.predict(pd.Series(act_tr.index)), index=act_tr.index)
e_tr = fc_tr - act_tr
print(f"in-sample Jan-Oct: MAE={e_tr.abs().mean():.4f} RMSE={np.sqrt((e_tr ** 2).mean()):.4f} R2={1 - (e_tr ** 2).sum() / ((act_tr - act_tr.mean()) ** 2).sum():.4f}")
print("in-sample monthly bias:", e_tr.groupby(e_tr.index.month).mean().round(4).to_dict())
# naive alternatives for Nov-Dec, all computable from train only
dow_eff = (act_tr.groupby(act_tr.index.dayofweek).mean() - act_tr.mean())
last28 = act_tr.iloc[-28:].mean()
naive_last = pd.Series(last28 + dow_eff.reindex(act.index.dayofweek).values, index=act.index)
e2 = naive_last - act
print(f"naive 'last-28-day level + DOW effect' forecast: bias={e2.mean():+.4f} MAE={e2.abs().mean():.4f} RMSE={np.sqrt((e2 ** 2).mean()):.4f}")
print("December daily table (actual vs forecast):")
tab = pd.DataFrame({"actual": act, "forecast": fc, "err": err})
print(tab[tab.index.month == 12].round(4).to_string())
tab.to_csv(f"{sys.argv[2]}/mi_forecast_vs_actual.csv")

print("\n" + "=" * 100)
print("F. STAGE-1 SENSITIVITY TO MARKET INDEX (elasticity) & DECEMBER CHART WITH ACTUAL INDEX")
base = dec.drop(columns=["predicted_rate"]).copy()
p_base = model.predict(base)
# batch-consistent variant: put the 31 chart rows into the validation batch so the same-day mean is available
city_lat, city_lon = model.featurizer_.city_lat_, model.featurizer_.city_lon_
chart = base.copy()
chart["pickup_lat"] = chart["pickup"].map(city_lat); chart["pickup_lon"] = chart["pickup"].map(city_lon)
chart["delivery_lat"] = chart["delivery"].map(city_lat); chart["delivery_lon"] = chart["delivery"].map(city_lon)
chart["market_index"] = np.nan
chart["load_id"] = [f"DEC-{i:02d}" for i in range(1, 32)]
cols = ["load_id", "pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "distance", "equipment", "weight", "date", "market_index"]
batch = pd.concat([va[cols], chart[cols]], ignore_index=True)
p_batch = model.predict(batch)[-31:]
cmp = pd.DataFrame({"date": base["date"], "committed_chart": np.round(p_base, 2), "with_actual_dec_index": np.round(p_batch, 2)})
cmp["diff_pct"] = (cmp["with_actual_dec_index"] / cmp["committed_chart"] - 1) * 100
cmp["mi_forecast"] = fc[fc.index.month == 12].values
cmp["mi_actual"] = act[act.index.month == 12].values
print(cmp.round(3).to_string())
print(f"chart level: committed mean=${cmp.committed_chart.mean():.2f} vs actual-index mean=${cmp.with_actual_dec_index.mean():.2f}; mean diff={cmp.diff_pct.mean():+.2f}% min={cmp.diff_pct.min():+.2f}% max={cmp.diff_pct.max():+.2f}%; mean |diff|={cmp.diff_pct.abs().mean():.2f}%")
print(f"committed chart: Dec1={p_base[0]:.2f} Dec31={p_base[-1]:.2f} change={(p_base[-1] / p_base[0] - 1) * 100:+.2f}% | actual-index chart: Dec1={p_batch[0]:.2f} Dec31={p_batch[-1]:.2f} change={(p_batch[-1] / p_batch[0] - 1) * 100:+.2f}%")
print("corr between the two chart shapes:", round(float(np.corrcoef(p_base, p_batch)[0, 1]), 3))
cmp.to_csv(f"{sys.argv[2]}/december_chart_compare.csv", index=False)
# elasticity: shift market index of the validation batch by +0.05 and see % change in prediction
va2 = va[cols].copy(); va2["market_index"] = va2["market_index"] + 0.05
el = np.log(model.predict(va2) / p_art) / 0.05
print(f"d log(rate) / d market_index (finite diff, whole-batch shift): mean={el.mean():.4f} p5={np.quantile(el, .05):.4f} p95={np.quantile(el, .95):.4f}")

print("\n" + "=" * 100)
print("G. BATCH-DEPENDENCE: SAME LOAD, DIFFERENT BATCH COMPOSITION")
rng = np.random.RandomState(0)
idx = rng.choice(len(va), size=1500, replace=False)
t0 = time.time()
single = np.array([model.predict(va.iloc[[i]][cols])[0] for i in idx])
dt_single = (time.time() - t0) / len(idx)
rel = (single / p_art[idx] - 1) * 100
print(f"single-row predict vs full-batch predict on the same {len(idx)} loads:")
print(f"   mean rel diff={rel.mean():+.3f}%  mean |rel diff|={np.abs(rel).mean():.3f}%  p50={np.median(np.abs(rel)):.3f}% p90={np.quantile(np.abs(rel), .9):.3f}% p99={np.quantile(np.abs(rel), .99):.3f}% max={np.abs(rel).max():.3f}%")
print(f"   mean |$ diff|=${np.mean(np.abs(single - p_art[idx])):.2f}  max |$ diff|=${np.max(np.abs(single - p_art[idx])):.2f}")
print(f"   share of loads whose quote moves by >1%: {np.mean(np.abs(rel) > 1) * 100:.1f}%  >2%: {np.mean(np.abs(rel) > 2) * 100:.1f}%  >5%: {np.mean(np.abs(rel) > 5) * 100:.1f}%")
print(f"   single-row latency: {dt_single * 1000:.1f} ms/row")
sub = va.iloc[idx].copy(); sub["rel"] = rel
print("   by month:", sub.groupby(sub.dt.dt.month)["rel"].agg(lambda s: f"mean={s.mean():+.2f}% mean|.|={s.abs().mean():.2f}%").to_dict())
print("   by market_index missing:", sub.groupby(sub.market_index.isna())["rel"].agg(lambda s: f"n={len(s)} mean={s.mean():+.2f}% mean|.|={s.abs().mean():.2f}%").to_dict())
# small batch of 4 loads on the same date (below the >=5 threshold) vs 5 loads
d0 = va[va.date == "2025-12-10"][cols]
p4 = model.predict(d0.iloc[:4]); p5 = model.predict(d0.iloc[:5]); pfull = p_art[va.index[va.date == "2025-12-10"]][:5]
print("   same 4 loads of 2025-12-10 priced in a batch of 4 vs a batch of 5 vs full file:")
print("     batch4 :", np.round(p4, 2))
print("     batch5 :", np.round(p5[:4], 2))
print("     full   :", np.round(pfull[:4], 2))

print("\n" + "=" * 100)
print("H. MALFORMED / UNEXPECTED INPUT HANDLING")
row = va.iloc[[0]][cols].copy()
print("base row:", row.to_dict("records")[0], "->", round(float(model.predict(row)[0]), 2))


def attempt(label, r):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = model.predict(r)
        print(f"   {label:55s} -> {np.round(out, 2)}")
    except Exception as exc:  # noqa: BLE001 - we want to report whatever happens
        print(f"   {label:55s} -> EXCEPTION {type(exc).__name__}: {str(exc)[:110]}")


for eq in ("Dry Van", "Reefer", "Flatbed", "dry van", "Step Deck", "Power Only", None):
    r = row.copy(); r["equipment"] = eq
    attempt(f"equipment={eq!r}", r)
r = row.copy(); r["distance"] = 0.0; attempt("distance=0", r)
r = row.copy(); r["distance"] = -331.4; attempt("distance negative", r)
r = row.copy(); r["distance"] = np.nan; attempt("distance NaN", r)
r = row.copy(); r["weight"] = 480000.0; attempt("weight=480,000 lb (typo x10)", r)
r = row.copy(); r["weight"] = 0.0; attempt("weight=0", r)
r = row.copy(); r["market_index"] = 9.0; attempt("market_index=9.0 (unit error)", r)
r = row.copy(); r["date"] = "2026-06-15"; attempt("date=2026-06-15 (next year)", r)
r = row.copy(); r["date"] = "2027-12-31"; attempt("date=2027-12-31", r)
r = row.copy(); r["date"] = "not-a-date"; attempt("date invalid string", r)
r = row.copy(); r["pickup"] = "Atlantis"; r["pickup_lat"] = np.nan; r["pickup_lon"] = np.nan; attempt("unknown city, coords NaN", r)
r = row[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy(); r["pickup"] = "Chicago"; attempt("chart-style input (no coords) + city unseen in train", r)
r = row.copy(); r["pickup_lat"] = 0.0; r["pickup_lon"] = 0.0; attempt("pickup coords = (0,0)", r)
r = row.copy(); r["delivery"] = r["pickup"]; r["delivery_lat"] = r["pickup_lat"]; r["delivery_lon"] = r["pickup_lon"]; attempt("pickup == delivery (hav=0)", r)
