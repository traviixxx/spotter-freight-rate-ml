"""Build the offline Sales desk with observed prices and date-only model scenarios."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.contracts import filter_training_labels
from src.historical_prices import COLUMNS, END, START, price_book
from src.manifest_utils import verify_manifest

ROOT = Path(__file__).resolve().parents[1]


def main():
    raw = pd.read_csv(ROOT / "data/train_test.csv")
    clean = filter_training_labels(raw.loc[raw.date.between(START, END)]).clean_frame
    book = price_book(clean)
    for key, group in clean.sort_values("date").groupby(COLUMNS):
        book[key]["observations"] = group[["date", "posted_rate"]].values.tolist()

    loads = pd.read_csv(ROOT / "data/validation.csv")
    manifest = verify_manifest(ROOT / "models/freight_rate_model.manifest.json", as_of_dates=loads.date)
    training = manifest["training_data"]
    if training["cutoff_date"] != END:
        raise ValueError("Review the frozen reference period when changing the training cutoff")
    model = joblib.load(ROOT / manifest["artifact"]["path"])
    dates = pd.date_range(pd.Timestamp(END) + pd.Timedelta(days=1), training["valid_until"]).strftime("%Y-%m-%d")
    # Vary only service date. Keep the shipment's own market index when supplied.
    cents = np.column_stack([
        np.rint(model.predict(loads.assign(date=day)) * 100).astype(int) for day in dates
    ])
    forecasts = pd.read_csv(ROOT / "reports/validation_pricing_decisions.csv",
                            usecols=["load_id", "predicted_rate", "confidence_tier", "band_lo_90", "band_hi_90"])
    loads = loads.merge(forecasts, on="load_id", how="left", validate="one_to_one")
    day_index = dates.get_indexer(loads.date)
    if (day_index < 0).any() or not np.array_equal(cents[np.arange(len(loads)), day_index],
                                                   np.rint(loads.predicted_rate * 100)):
        raise ValueError("Scenario price on service date must match the exported quote forecast")
    loads["curve_cents"] = cents.tolist()
    columns = ["load_id", *COLUMNS, "weight", "date", "predicted_rate", "confidence_tier",
               "band_lo_90", "band_hi_90", "curve_cents"]
    payload = dict(start=START, end=END, sha256=training["sha256"], dates=dates.tolist(),
                   model_sha256=manifest["artifact"]["sha256"], q=manifest["conformal_q_by_tier"],
                   book={"|".join(key): value for key, value in book.items()},
                   loads=json.loads(loads[columns].to_json(orient="values")))
    (ROOT / "reports/sales_reference.js").write_text(
        "globalThis.salesReference=" + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()
