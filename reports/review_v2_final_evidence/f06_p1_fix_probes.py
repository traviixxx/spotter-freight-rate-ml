"""Re-run the four P1 probes of Freight_V2_Final_vs_First_f913a36.md on the fixed working tree.

Uses the committed artifact with the fixed code, so it shows what a caller of the shipped model gets.
Usage: python -I f06_p1_fix_probes.py <repo root or export of the fixed tree>
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")

from src.contracts import filter_training_labels  # noqa: E402
from src.quote_decisions import sales_decisions  # noqa: E402

model = joblib.load(ROOT / "models/freight_rate_model.joblib")
val = pd.read_csv(ROOT / "data/validation.csv")
row = val.iloc[[0]].copy()

print("=" * 100)
print("P1 #2. DATES BEYOND THE VALIDATED HORIZON (manifest valid_until 2025-12-31), direct model calls")
for day in ("2025-12-31", "2026-01-01", "2027-01-01"):
    d = model.predict_with_details(row.assign(date=day), strict=False).iloc[0]
    print(f"   predict_with_details(date={day}) -> status {d.status}, price {d.predicted_rate}, reasons [{d.reject_reasons}]")
try:
    model.predict(row.assign(date="2027-01-01"))
    print("   predict(date=2027-01-01) -> priced")
except ValueError as exc:
    print(f"   predict(date=2027-01-01) -> ValueError: {exc}")
print(f"   predict(date=2027-01-01, enforce_horizon=False) -> {model.predict(row.assign(date='2027-01-01'), enforce_horizon=False)[0]:.2f}  [explicit opt-out for backtests]")

print("\n" + "=" * 100)
print("P1 #3. BLANK PICKUP / DELIVERY WITH VALID COORDINATES")
for col, label, value in (("pickup", "''", ""), ("pickup", "None", None), ("pickup", "'   '", "   "), ("delivery", "None", None)):
    d = model.predict_with_details(row.assign(**{col: value}), strict=False).iloc[0]
    print(f"   {col:8s} = {label:6s} -> status {d.status}, price {d.predicted_rate}, reasons [{d.reject_reasons}]")
batch = val.iloc[:5].copy()
batch.loc[batch.index[2], "pickup"] = ""
d = model.predict_with_details(batch, strict=False)
print(f"   batch of 5 with one blank pickup -> statuses {d.status.tolist()}")

print("\n" + "=" * 100)
print("P1 #4. POLICY FIELDS IN THE SALES REPORT")
clean = filter_training_labels(pd.read_csv(ROOT / "data/train_test.csv")).clean_frame
q = json.loads((ROOT / "models/freight_rate_model.manifest.json").read_text())["conformal_q_by_tier"]
details = model.predict_with_details(val, strict=True, conformal_q_by_tier=q)
snap = json.loads((ROOT / "examples/sales_market.json").read_text())
base, outcomes = snap["quotes"]["TE-000001"], snap["outcomes"]
print(f"   fields in the shipped example report: {sorted(base)}")


def decide(**changes):
    d, _ = sales_decisions(val, clean, details, {"quotes": {"TE-000001": {**base, **changes}}, "outcomes": outcomes})
    r = d.iloc[0]
    return f"decision={r.decision:11s} reason={r.reason:20s} min_margin={r.min_margin} q={r.event_probability} Quality={r.margin_quality_pct} floor={r.floor_usd}"


print("   as shipped (quote 1000)                    ", decide())
print("   quote 1050                                 ", decide(quote_usd=1050))
print("   report sets min_margin=0, quote 1050       ", decide(min_margin=0, quote_usd=1050))
print("   report sets half_life_days=1               ", decide(half_life_days=1))
print("   report sets target_quality=0.5             ", decide(target_quality=0.5))
print("   STILL OPEN BY DESIGN - self-declared costs 500, quote 700 (model says 855):")
print("                                              ", decide(usual_costs=[[500, 1]], event_costs=[[500, 1]], quote_usd=700))

print("\n" + "=" * 100)
print("UNCHANGED OUTPUTS")
committed = pd.read_csv(ROOT / "validation_predictions.csv")
print(f"   committed artifact + fixed code vs committed validation_predictions.csv: max |diff| = {np.abs(np.round(details.predicted_rate, 2) - committed.predicted_rate).max():.4f} USD on {len(committed)} loads, rejected {int((details.status == 'REJECTED').sum())}")
