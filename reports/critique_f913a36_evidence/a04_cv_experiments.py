"""Re-run the snapshot's temporal CV with per-row outputs, plus ablations and alternative city holdouts.

Writes one long CSV of per-row predictions so later analyses need no refits.
"""
from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

SNAP = sys.argv[1]
OUT = sys.argv[2]
sys.path.insert(0, SNAP)

import src.model as M  # noqa: E402
from src.features import FreightFeatureProcessor  # noqa: E402
from src.model import HybridFreightRateModel  # noqa: E402

warnings.simplefilter("ignore")

df = pd.read_csv(f"{SNAP}/data/train_test.csv")
df["dt"] = pd.to_datetime(df["date"])
RPM = df["posted_rate"] / df["distance"]
df["clean"] = (RPM > 1.30) & (RPM < 3.80)

FOLDS = [
    ("F1_JanApr_MayJun", "2025-04-30", "2025-05-01", "2025-06-30"),
    ("F2_JanJun_JulAug", "2025-06-30", "2025-07-01", "2025-08-31"),
    ("F3_JanJul_AugSep", "2025-07-31", "2025-08-01", "2025-09-30"),
    ("F4_JanAug_SepOct", "2025-08-31", "2025-09-01", "2025-10-31"),
]
N_SPLINE = 8  # SplineTransformer(n_knots=7, degree=3, include_bias=False)


def make_fp(drop_cols: list[int]) -> type:
    class _FP(FreightFeatureProcessor):
        def build_structural_matrix(self, proc: pd.DataFrame) -> np.ndarray:
            X = super().build_structural_matrix(proc)
            keep = np.ones(X.shape[1], dtype=bool)
            keep[drop_cols] = False
            return X[:, keep]

    return _FP


# calendar block = last 9 structural columns: [trend, sin, cos, month_prog, eoq, eoq*flat, eoq*reef, eoqm*flat, eoqm*reef]
FP_VARIANTS = {
    "default": FreightFeatureProcessor,
    "no_trend_harm": make_fp([-9, -8, -7]),
    "no_eoq": make_fp([-5, -4, -3, -2, -1]),
    "no_hav_terms": make_fp([N_SPLINE + 2, N_SPLINE + 3]),
}

CONFIGS = [
    # name, feature-processor variant, model kwargs
    ("final_hybrid", "default", dict(model_type="hybrid")),
    ("hybrid_no_lane_eb", "default", dict(model_type="hybrid", use_lane_eb=False)),
    ("hybrid_one_seed", "default", dict(model_type="hybrid", gbdt_seeds=(42,))),
    ("ridge_tps_eb", "default", dict(model_type="ridge")),
    ("ridge_tps_no_eb", "default", dict(model_type="ridge", use_lane_eb=False)),
    ("ridge_no_tps_no_eb", "default", dict(model_type="ridge", use_spatial_interp=False, use_lane_eb=False)),
    ("hybrid_no_trend_harm", "no_trend_harm", dict(model_type="hybrid")),
    ("hybrid_no_eoq", "no_eoq", dict(model_type="hybrid")),
    ("hybrid_no_hav_terms", "no_hav_terms", dict(model_type="hybrid")),
    ("hgb_only", "default", dict(model_type="hgb", gbdt_seeds=(42,))),
]

out_rows: list[pd.DataFrame] = []


def record(config: str, split: str, te: pd.DataFrame, pred: np.ndarray, extra: dict | None = None) -> None:
    r = pd.DataFrame({"load_id": te["load_id"].values, "config": config, "split": split, "y": te["posted_rate"].values, "pred": pred})
    for k, v in (extra or {}).items():
        r[k] = v
    out_rows.append(r)


def summarize(config: str, split: str, y: np.ndarray, p: np.ndarray) -> str:
    le = np.log(p / y)
    return (f"{config:24s} {split:22s} n={len(y):5d} RMSE=${np.sqrt(np.mean((y - p) ** 2)):6.2f} MAE=${np.mean(np.abs(y - p)):5.2f} "
            f"MAPE={np.mean(np.abs(p / y - 1)) * 100:5.3f}% bias={np.mean(p / y - 1) * 100:+.3f}% logSD={np.std(le) * 100:.3f}%")


t_all = time.time()
print("=== TEMPORAL CV (their protocol: predict on the RPM-band-clean test subset) ===", flush=True)
for name, fp_key, kwargs in CONFIGS:
    M.FreightFeatureProcessor = FP_VARIANTS[fp_key]
    t0 = time.time()
    for split, tr_end, va_start, va_end in FOLDS:
        f_tr = df[df["dt"] <= tr_end]
        f_te = df[(df["dt"] >= va_start) & (df["dt"] <= va_end) & df["clean"]]
        mdl = HybridFreightRateModel(**kwargs).fit(f_tr)
        p = mdl.predict(f_te)
        record(name, split, f_te, p)
        print(summarize(name, split, f_te["posted_rate"].values, p), flush=True)
    print(f"   [{name}] done in {time.time() - t0:.0f}s", flush=True)
M.FreightFeatureProcessor = FreightFeatureProcessor

print("\n=== TRIVIAL BASELINES (what a salesman gets without the ML stack) ===", flush=True)


def prep_simple(d: pd.DataFrame, w_med: float) -> pd.DataFrame:
    o = pd.DataFrame(index=d.index)
    o["logd"] = np.log(d["distance"])
    o["logd2"] = o["logd"] ** 2
    o["flat"] = (d["equipment"] == "Flatbed").astype(float)
    o["reef"] = (d["equipment"] == "Reefer").astype(float)
    o["w"] = d["weight"].abs().fillna(w_med) / 1e4
    mi_day = d.groupby("dt")["market_index"].transform("mean")
    o["mi"] = mi_day
    o["doy"] = d["dt"].dt.dayofyear / 365.0
    return o


for split, tr_end, va_start, va_end in FOLDS:
    f_tr = df[(df["dt"] <= tr_end) & df["clean"]]
    f_te = df[(df["dt"] >= va_start) & (df["dt"] <= va_end) & df["clean"]]
    w_med = float(f_tr["weight"].abs().median())
    Xtr = prep_simple(f_tr, w_med); Xte = prep_simple(f_te, w_med)
    A = np.column_stack([np.ones(len(Xtr)), Xtr.values]); B = np.column_stack([np.ones(len(Xte)), Xte.values])
    beta, *_ = np.linalg.lstsq(A, np.log(f_tr["posted_rate"].values), rcond=None)
    p = np.exp(B @ beta)
    record("ols_7feat", split, f_te, p)
    print(summarize("ols_7feat", split, f_te["posted_rate"].values, p), flush=True)
    # pure lookup: median RPM by (equipment, distance decile) from training, no market adjustment
    edges = np.quantile(f_tr["distance"], np.linspace(0, 1, 11)); edges[0], edges[-1] = 0, 1e9
    key_tr = pd.cut(f_tr["distance"], edges, labels=False)
    tab = (f_tr["posted_rate"] / f_tr["distance"]).groupby([f_tr["equipment"], key_tr]).median()
    key_te = pd.cut(f_te["distance"], edges, labels=False)
    p2 = np.array([tab.get((e, k), np.nan) for e, k in zip(f_te["equipment"], key_te)]) * f_te["distance"].values
    record("rpm_lookup", split, f_te, p2)
    print(summarize("rpm_lookup", split, f_te["posted_rate"].values, p2), flush=True)

print("\n=== SPATIO-TEMPORAL HOLDOUTS: their 8 cities, 5 random 8-city sets, and the 8 convex-hull-vertex cities ===", flush=True)
tr_temp = df[df["dt"] <= "2025-08-31"]
te_temp = df[(df["dt"] >= "2025-09-01") & df["clean"]]
xy = pd.read_csv(f"{OUT}/city_xy.csv", index_col=0)
cities = sorted(set(df.pickup) | set(df.delivery))
XY = np.column_stack([xy.loc[cities, "lat"].values, xy.loc[cities, "lon"].values * 0.81])
hull_cities = [cities[i] for i in ConvexHull(XY).vertices]
sets = {"ST_orig": ["Baltimore", "Buffalo", "Dallas", "Fresno", "Madison", "New Orleans", "Phoenix", "Savannah"], "ST_hull_edge": hull_cities}
for s in range(1, 6):
    sets[f"ST_rand{s}"] = list(np.random.RandomState(100 + s).choice(cities, 8, replace=False))
for split, held in sets.items():
    held_set = set(held)
    tr_st = tr_temp[(~tr_temp["pickup"].isin(held_set)) & (~tr_temp["delivery"].isin(held_set))]
    unseen = (te_temp["pickup"].isin(held_set) | te_temp["delivery"].isin(held_set)).values
    for name, kwargs in (("final_hybrid", dict(model_type="hybrid")), ("ridge_no_tps_no_eb", dict(model_type="ridge", use_spatial_interp=False, use_lane_eb=False))):
        mdl = HybridFreightRateModel(**kwargs).fit(tr_st)
        p = mdl.predict(te_temp)
        record(name, split, te_temp, p, {"unseen_city": unseen})
        print(summarize(name, split + ":unseen", te_temp["posted_rate"].values[unseen], p[unseen]), "| held:", ",".join(sorted(held)) if name == "final_hybrid" else "", flush=True)
        print(summarize(name, split + ":seen", te_temp["posted_rate"].values[~unseen], p[~unseen]), flush=True)

res = pd.concat(out_rows, ignore_index=True)
res.to_csv(f"{OUT}/cv_rows.csv", index=False)
print(f"\nwrote {len(res):,} rows to cv_rows.csv in {time.time() - t_all:.0f}s total", flush=True)
