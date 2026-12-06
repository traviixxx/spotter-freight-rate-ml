from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.contracts import filter_training_labels
from src.manifest_utils import sha256_file, verify_manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify model manifest and generate idempotent validation & December predictions."
    )
    parser.add_argument("--model", default="models/freight_rate_model.joblib")
    parser.add_argument("--manifest", default="models/freight_rate_model.manifest.json")
    parser.add_argument("--train-data", default="data/train_test.csv")
    parser.add_argument("--validation", default="data/validation.csv")
    parser.add_argument("--template", default="data/validation_predictions_template.csv")
    parser.add_argument("--output", default="validation_predictions.csv")
    parser.add_argument("--decisions-out", default="reports/validation_pricing_decisions.csv")
    parser.add_argument("--summary-out", default="reports/inference_summary.json")
    parser.add_argument("--december-inputs", default="data/december_chart_inputs.csv")
    parser.add_argument("--december-output", default="data/december_chart_inputs.csv")
    parser.add_argument("--sales-market", type=Path, help="JSON snapshot of Sales reports and resolved events")
    args = parser.parse_args()

    val_df = pd.read_csv(args.validation)
    dec_df = pd.read_csv(args.december_inputs)

    # 1. Verify artifact manifest (SHA-256, library versions, valid horizon) before scoring
    manifest = verify_manifest(
        Path(args.manifest),
        as_of_dates=pd.concat([val_df["date"], dec_df["date"]], ignore_index=True),
        check_data=True,
    )
    for file_path, section in ((args.model, "artifact"), (args.train_data, "training_data")):
        if sha256_file(Path(file_path)) != manifest[section]["sha256"]:
            raise SystemExit(f"Manifest mismatch for selected {section}: {file_path}")
    conformal_q = manifest["conformal_q_by_tier"]
    model = joblib.load(args.model)

    # 2. Score validation.csv (100% single-row idempotent) with tiered conformal bands & decomposition
    train_clean = filter_training_labels(pd.read_csv(args.train_data)).clean_frame
    market_bytes = args.sales_market.read_bytes() if args.sales_market else None
    market = json.loads(market_bytes) if market_bytes is not None else None
    if market_bytes is not None and (not isinstance(market, dict) or
                                    not isinstance(market.get("quotes"), dict) or
                                    not isinstance(market.get("outcomes"), list)):
        raise ValueError("Sales snapshot requires quotes object and outcomes list")
    val_details, env_counts = model.predict_quotes(val_df, train_clean, conformal_q, market)
    val_preds = np.round(val_details["predicted_rate"].to_numpy(dtype=float), 2)

    template_df = pd.read_csv(args.template)
    pred_map = pd.Series(val_preds, index=val_df["load_id"].astype(str))
    submission = pd.DataFrame(
        {
            "load_id": template_df["load_id"].astype(str),
            "predicted_rate": template_df["load_id"].astype(str).map(pred_map),
        }
    )
    if submission["predicted_rate"].isna().any() or (submission["predicted_rate"] <= 0).any():
        raise SystemExit("Invalid or missing predicted_rate in validation submission.")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)

    # Export full operational decision table (bands, flags, guardrail, multiplicative decomposition)
    decisions = pd.concat(
        [
            val_df[["load_id", "date", "pickup", "delivery", "distance", "equipment"]].reset_index(drop=True),
            val_details.reset_index(drop=True),
        ],
        axis=1,
    )
    decisions["predicted_rate"] = val_preds
    decisions["band_lo_90"] = np.round(decisions["band_lo_90"], 2)
    decisions["band_hi_90"] = np.round(decisions["band_hi_90"], 2)
    dec_tbl_path = Path(args.decisions_out)
    dec_tbl_path.parent.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(dec_tbl_path, index=False)

    # 3. Predict 31 fixed December rows (standalone MarketIndexForecaster fallback)
    dec_details = model.predict_with_details(dec_df, strict=True, conformal_q_by_tier=conformal_q)
    dec_preds = np.round(dec_details["predicted_rate"].to_numpy(dtype=float), 2)
    dec_df["predicted_rate"] = dec_preds
    dec_df.to_csv(args.december_output, index=False)

    min_idx = int(np.argmin(dec_preds))
    max_idx = int(np.argmax(dec_preds))
    summary = {
        "manifest_sha256": manifest["artifact"]["sha256"],
        "sales_snapshot_sha256": hashlib.sha256(market_bytes).hexdigest() if market_bytes is not None else None,
        "margin_decisions": val_details["decision"].value_counts().to_dict(),
        "validation_n": int(len(submission)),
        "validation_mean_usd": round(float(submission["predicted_rate"].mean()), 2),
        "validation_median_usd": round(float(submission["predicted_rate"].median()), 2),
        "validation_min_usd": round(float(submission["predicted_rate"].min()), 2),
        "validation_max_usd": round(float(submission["predicted_rate"].max()), 2),
        "validation_tier_counts": {str(k): int(v) for k, v in val_details["confidence_tier"].value_counts().items()},
        "validation_envelope_counts": env_counts,
        "december_min_usd": float(dec_preds[min_idx]),
        "december_min_date": str(dec_df.loc[min_idx, "date"]),
        "december_max_usd": float(dec_preds[max_idx]),
        "december_max_date": str(dec_df.loc[max_idx, "date"]),
    }
    Path(args.summary_out).write_text(json.dumps(summary, indent=2))

    print(
        f"Saved {len(submission):,} predictions -> {out_path} "
        f"(mean=${summary['validation_mean_usd']:,.2f}, median=${summary['validation_median_usd']:,.2f}, "
        f"range=${summary['validation_min_usd']:,.2f}-${summary['validation_max_usd']:,.2f})"
    )
    print(f"Envelope guardrail counts: {env_counts}")
    print(
        f"Saved 31 December predictions -> {args.december_output} "
        f"(min=${summary['december_min_usd']:,.2f} on {summary['december_min_date']}, "
        f"max=${summary['december_max_usd']:,.2f} on {summary['december_max_date']})"
    )


if __name__ == "__main__":
    main()
