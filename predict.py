from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate final validation predictions and fixed December chart predictions."
    )
    parser.add_argument(
        "--model",
        default="models/freight_rate_model.joblib",
        help="Path to trained HybridFreightRateModel artifact.",
    )
    parser.add_argument(
        "--validation",
        default="data/validation.csv",
        help="Path to validation loads CSV.",
    )
    parser.add_argument(
        "--template",
        default="data/validation_predictions_template.csv",
        help="Path to validation predictions template CSV.",
    )
    parser.add_argument(
        "--output",
        default="validation_predictions.csv",
        help="Output path for completed validation predictions CSV.",
    )
    parser.add_argument(
        "--december-inputs",
        default="data/december_chart_inputs.csv",
        help="Path to December fixed-lane input CSV.",
    )
    parser.add_argument(
        "--december-output",
        default="data/december_chart_inputs.csv",
        help="Output path for completed December fixed-lane CSV.",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.is_file():
        raise SystemExit(f"Model artifact not found: {model_path}. Run `python train.py` first.")

    model = joblib.load(model_path)

    # 1. Predict all 12,000 validation loads aligned strictly to template order
    val_df = pd.read_csv(args.validation)
    template_df = pd.read_csv(args.template)

    val_preds = np.round(model.predict(val_df), 2)
    pred_map = pd.Series(val_preds, index=val_df["load_id"].astype(str))

    submission = pd.DataFrame(
        {
            "load_id": template_df["load_id"].astype(str),
            "predicted_rate": template_df["load_id"].astype(str).map(pred_map),
        }
    )
    if submission["predicted_rate"].isna().any():
        missing_count = int(submission["predicted_rate"].isna().sum())
        raise SystemExit(f"Failed to match {missing_count} load_id values in template.")
    if (submission["predicted_rate"] <= 0).any():
        raise SystemExit("Non-positive predicted_rate detected.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)
    print(
        f"Saved {len(submission):,} validation predictions to {out_path} "
        f"(mean=${submission['predicted_rate'].mean():,.2f}, "
        f"median=${submission['predicted_rate'].median():,.2f}, "
        f"min=${submission['predicted_rate'].min():,.2f}, "
        f"max=${submission['predicted_rate'].max():,.2f})."
    )

    # 2. Predict all 31 December fixed-lane rows
    dec_df = pd.read_csv(args.december_inputs)
    dec_preds = np.round(model.predict(dec_df), 2)
    dec_df["predicted_rate"] = dec_preds

    dec_out_path = Path(args.december_output)
    dec_out_path.parent.mkdir(parents=True, exist_ok=True)
    dec_df.to_csv(dec_out_path, index=False)
    print(
        f"Saved {len(dec_df)} December predictions to {dec_out_path} "
        f"(range=${dec_df['predicted_rate'].min():,.2f} - ${dec_df['predicted_rate'].max():,.2f})."
    )


if __name__ == "__main__":
    main()
