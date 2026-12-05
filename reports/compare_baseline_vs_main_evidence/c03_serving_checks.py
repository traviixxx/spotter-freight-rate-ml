"""Serving-safety checks run identically against one branch's committed artifact.

Usage: python -I c03_serving_checks.py <snapshot> <kind: orig|refactor> <out_prefix>
Writes <out_prefix>_val.csv (validation predictions recomputed from the artifact) and prints checks.
"""
from __future__ import annotations

import sys
import warnings

import joblib
import numpy as np
import pandas as pd

SNAP, KIND, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, SNAP)
warnings.simplefilter("ignore")
model = joblib.load(f"{SNAP}/models/freight_rate_model.joblib")


def predict(frame: pd.DataFrame) -> np.ndarray:
    if KIND == "orig":
        return np.asarray(model.predict(frame), float)
    return np.asarray(model.predict(frame, strict=False), float)


def safe(frame: pd.DataFrame) -> str:
    try:
        v = predict(frame)
    except Exception as e:  # report the failure mode itself
        return f"EXCEPTION {type(e).__name__}"
    return "refused (NaN)" if np.isnan(v).all() else f"{v[0]:.2f}"


va = pd.read_csv(f"{SNAP}/data/validation.csv")
p = predict(va)
pd.DataFrame({"load_id": va.load_id, "pred": p}).to_csv(f"{OUT}_val.csv", index=False)
committed = pd.read_csv(f"{SNAP}/validation_predictions.csv").set_index("load_id").predicted_rate
print(f"[{KIND}] artifact reproduces committed validation_predictions.csv: max |diff| = {np.max(np.abs(p - committed.loc[va.load_id].values)):.6f}")

base = va.iloc[[0]].copy()
print(f"base row {base.load_id.iloc[0]} {base.equipment.iloc[0]} {base.distance.iloc[0]} mi -> {safe(base)}")
cases = {
    "equipment='Step Deck'": dict(equipment="Step Deck"),
    "equipment='dry van' (case)": dict(equipment="dry van"),
    "distance=0": dict(distance=0.0),
    "distance=-5": dict(distance=-5.0),
    "distance=NaN": dict(distance=np.nan),
    "market_index=9.0 (unit x10)": dict(market_index=9.0),
    "market_index=NaN": dict(market_index=np.nan),
    "weight=480000 (x10)": dict(weight=480000.0),
    "weight=NaN": dict(weight=np.nan),
    "pickup coords (0,0)": dict(pickup_lat=0.0, pickup_lon=0.0),
    "unknown city, coords NaN": dict(pickup="Atlantis", pickup_lat=np.nan, pickup_lon=np.nan),
    "date='not-a-date'": dict(date="not-a-date"),
    "date=2027-12-31 (far beyond horizon)": dict(date="2027-12-31"),
}
for name, ch in cases.items():
    print(f"   {name:40s} -> {safe(base.assign(**ch))}")

bad = va.head(20).copy()
bad.loc[bad.index[3], "distance"] = np.nan
bad.loc[bad.index[7], "date"] = "not-a-date"
try:
    out = predict(bad)
    print(f"   batch of 20 with 2 bad rows -> {int(np.isfinite(out).sum())} priced, {int(np.isnan(out).sum())} NaN")
except Exception as e:
    print(f"   batch of 20 with 2 bad rows -> whole batch fails: {type(e).__name__}")

day = va[va.date == "2025-12-10"].head(8)
batch = predict(day)
single = np.array([predict(day.iloc[[i]])[0] for i in range(len(day))])
print(f"   batch vs single-row on 8 loads of 2025-12-10: max relative gap = {np.max(np.abs(single / batch - 1)):.4%}")
sub = va.sample(1500, random_state=0)
gap = np.array([predict(sub.iloc[[i]])[0] for i in range(len(sub))]) / predict(sub) - 1
print(f"   batch vs single-row on 1,500 random loads: mean |gap| = {np.mean(np.abs(gap)):.4%}, max = {np.max(np.abs(gap)):.4%}")

row = va[va.equipment == "Dry Van"].iloc[[0]]
for a, b in (("2025-12-31", "2026-01-01"), ("2025-09-30", "2025-10-01"), ("2025-12-30", "2025-12-31")):
    pa, pb = predict(row.assign(date=a))[0], predict(row.assign(date=b))[0]
    print(f"   same Dry Van load {a} -> {b}: {pa:.2f} -> {pb:.2f} ({pb / pa - 1:+.2%})")
ids = ["TE-002908", "TE-006059", "TE-006506"]
print("   Allentown<->New York quotes:", dict(zip(ids, np.round(p[va.load_id.isin(ids).to_numpy()], 2))))
