"""Check the Sales release against the submission files and paired OOS evidence."""
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2]
prices = pd.read_csv(root / "validation_predictions.csv")
template = pd.read_csv(root / "data/validation_predictions_template.csv")
decisions = pd.read_csv(root / "reports/validation_pricing_decisions.csv")
assert list(prices) == ["load_id", "predicted_rate"]
assert len(prices) == 12000 and prices.load_id.is_unique and prices.load_id.equals(template.load_id)
assert np.isfinite(prices.predicted_rate).all() and prices.predicted_rate.gt(0).all()
aligned = prices.merge(decisions, on="load_id", validate="one_to_one")
assert len(aligned) == len(prices) == len(decisions)
assert aligned.predicted_rate_x.equals(aligned.predicted_rate_y)
assert decisions.quote_usd.isna().all() and decisions.margin_quality_pct.isna().all()
print(f"Submission: {len(prices)} matched IDs, all forecasts finite and positive")
print(f"Historical references: {decisions.p50_usd.count()}/{len(decisions)}")
print("No Sales snapshot: 0 supplied NETs, 0 margin-quality estimates")

rows = pd.read_csv(root / "reports/review_v2_evidence/v01_rows.csv.gz").dropna(subset=["p50", "model"])
print(f"Paired backtest: {len(rows)} load/fold rows, {rows.load_id.nunique()} distinct loads")
for name in ("p50", "model"):
    error = (rows[name] / rows.posted_rate - 1).abs()
    print(f"{name}: MAPE {100 * error.mean():.2f}%, within 5% {100 * error.le(.05).mean():.1f}%")
