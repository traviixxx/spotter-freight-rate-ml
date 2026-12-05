from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.model import HybridFreightRateModel


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "MAPE_pct": round(float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 5),
    }


def clean_eval_subset(df: pd.DataFrame) -> pd.DataFrame:
    rpm = df["posted_rate"] / df["distance"]
    return df[(rpm > 1.30) & (rpm < 3.80)].copy()


def run_validation_suite(df: pd.DataFrame, metrics_out: Path) -> dict:
    df = df.copy()
    df["dt"] = pd.to_datetime(df["date"])
    results: dict = {}

    # 1. Random 80/20 Split vs Temporal Split (demonstrating quote_signal & extrapolation traps)
    print("Running Split Comparison (Random 80/20 vs Temporal Jan-Aug -> Sep-Oct)...")
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(df))
    tr_rand, te_rand = df.iloc[perm[:38400]], df.iloc[perm[38400:]]
    te_rand_clean = clean_eval_subset(te_rand)

    tr_temp = df[df["dt"] <= "2025-08-31"]
    te_temp = df[df["dt"] >= "2025-09-01"]
    te_temp_clean = clean_eval_subset(te_temp)

    split_cmp = {}
    for label, cfg in [
        (
            "Naive_GBDT_Raw_With_QuoteSignal",
            dict(
                clean_outliers=False,
                fix_weight=False,
                drop_quote_signal=False,
                use_spatial_interp=False,
                use_lane_eb=False,
                use_eoq_and_trend=False,
                model_type="hgb",
                gbdt_seeds=(42,),
            ),
        ),
        (
            "Clean_GBDT_No_QuoteSignal",
            dict(
                clean_outliers=True,
                fix_weight=True,
                drop_quote_signal=True,
                use_spatial_interp=True,
                use_lane_eb=False,
                use_eoq_and_trend=True,
                model_type="hgb",
                gbdt_seeds=(42,),
            ),
        ),
        (
            "Hybrid_Structural_TPS_GBDT_LaneEB",
            dict(model_type="hybrid"),
        ),
    ]:
        m_rand = HybridFreightRateModel(**cfg).fit(tr_rand)
        m_temp = HybridFreightRateModel(**cfg).fit(tr_temp)
        split_cmp[label] = {
            "random_80_20_clean": compute_metrics(te_rand_clean["posted_rate"].values, m_rand.predict(te_rand_clean)),
            "temporal_sep_oct_clean": compute_metrics(te_temp_clean["posted_rate"].values, m_temp.predict(te_temp_clean)),
            "temporal_sep_oct_raw": compute_metrics(te_temp["posted_rate"].values, m_temp.predict(te_temp)),
        }
        print(
            f"  {label}: Random RMSE=${split_cmp[label]['random_80_20_clean']['RMSE']:.2f} | "
            f"Temporal Clean RMSE=${split_cmp[label]['temporal_sep_oct_clean']['RMSE']:.2f} | "
            f"Temporal Raw MAE=${split_cmp[label]['temporal_sep_oct_raw']['MAE']:.2f}"
        )
    results["split_comparison"] = split_cmp

    # 2. Spatio-Temporal Holdout (Jan-Aug minus 8 Masked Cities -> Sep-Oct)
    print("\nRunning Spatio-Temporal Holdout (8 Masked Unseen Cities + 2-Month Horizon)...")
    heldout_cities = {
        "Baltimore",
        "Buffalo",
        "Dallas",
        "Fresno",
        "Madison",
        "New Orleans",
        "Phoenix",
        "Savannah",
    }
    tr_st = tr_temp[
        (~tr_temp["pickup"].isin(heldout_cities)) & (~tr_temp["delivery"].isin(heldout_cities))
    ]
    unseen_mask = (
        te_temp_clean["pickup"].isin(heldout_cities) | te_temp_clean["delivery"].isin(heldout_cities)
    ).values

    st_results = {}
    for label, cfg in [
        (
            "Raw_GBDT_Baseline",
            dict(
                clean_outliers=False,
                fix_weight=False,
                drop_quote_signal=False,
                use_spatial_interp=False,
                use_lane_eb=False,
                use_eoq_and_trend=False,
                model_type="hgb",
                gbdt_seeds=(42,),
            ),
        ),
        ("Random_Forest", dict(model_type="rf")),
        ("HistGradientBoosting", dict(model_type="hgb", gbdt_seeds=(42, 102))),
        (
            "Structural_Ridge_No_Spatial",
            dict(model_type="ridge", use_spatial_interp=False, use_lane_eb=False),
        ),
        ("Structural_Ridge_TPS_LaneEB", dict(model_type="ridge")),
        ("Hybrid_Ensemble_Final", dict(model_type="hybrid")),
    ]:
        mdl = HybridFreightRateModel(**cfg).fit(tr_st)
        preds = mdl.predict(te_temp_clean)
        st_results[label] = {
            "all_sep_oct": compute_metrics(te_temp_clean["posted_rate"].values, preds),
            "unseen_cities_only": compute_metrics(
                te_temp_clean["posted_rate"].values[unseen_mask], preds[unseen_mask]
            ),
        }
        print(
            f"  {label:30s}: All RMSE=${st_results[label]['all_sep_oct']['RMSE']:6.2f} | "
            f"Unseen Cities RMSE=${st_results[label]['unseen_cities_only']['RMSE']:6.2f}"
        )
    results["spatio_temporal_holdout"] = st_results

    # 3. 4-Fold Expanding-Window 2-Month Horizon Temporal CV
    print("\nRunning 4-Fold Expanding-Window Temporal Cross-Validation...")
    folds = [
        ("Fold1_JanApr_to_MayJun", "2025-04-30", "2025-05-01", "2025-06-30"),
        ("Fold2_JanJun_to_JulAug", "2025-06-30", "2025-07-01", "2025-08-31"),
        ("Fold3_JanJul_to_AugSep", "2025-07-31", "2025-08-01", "2025-09-30"),
        ("Fold4_JanAug_to_SepOct", "2025-08-31", "2025-09-01", "2025-10-31"),
    ]
    cv_results = {}
    for m_label, m_cfg in [
        ("Random_Forest", dict(model_type="rf")),
        ("HistGradientBoosting", dict(model_type="hgb", gbdt_seeds=(42,))),
        ("Structural_Ridge_TPS_LaneEB", dict(model_type="ridge")),
        ("Hybrid_Ensemble_Final", dict(model_type="hybrid")),
    ]:
        fold_metrics = {}
        for f_name, tr_end, va_start, va_end in folds:
            f_tr = df[df["dt"] <= tr_end]
            f_va = clean_eval_subset(df[(df["dt"] >= va_start) & (df["dt"] <= va_end)])
            mdl = HybridFreightRateModel(**m_cfg).fit(f_tr)
            fold_metrics[f_name] = compute_metrics(f_va["posted_rate"].values, mdl.predict(f_va))
        mean_summary = {
            metric: round(float(np.mean([fm[metric] for fm in fold_metrics.values()])), 4 if metric == "R2" else 2)
            for metric in ("RMSE", "MAE", "MAPE_pct", "R2")
        }
        cv_results[m_label] = {"folds": fold_metrics, "mean": mean_summary}
        print(
            f"  {m_label:30s}: Mean RMSE=${mean_summary['RMSE']:6.2f}, "
            f"MAE=${mean_summary['MAE']:5.2f}, MAPE={mean_summary['MAPE_pct']:4.2f}%"
        )
    results["expanding_temporal_cv"] = cv_results

    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved validation benchmark summary to {metrics_out}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Spotter AI Freight Rate Prediction model.")
    parser.add_argument("--train-data", default="data/train_test.csv", help="Path to development CSV.")
    parser.add_argument(
        "--model-out",
        default="models/freight_rate_model.joblib",
        help="Output path for trained model artifact.",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run expanding-window temporal & spatial cross-validation benchmarks before final fit.",
    )
    parser.add_argument(
        "--metrics-out",
        default="reports/validation_metrics.json",
        help="Output path for validation benchmark JSON.",
    )
    args = parser.parse_args()

    t0 = time.time()
    train_df = pd.read_csv(args.train_data)
    print(f"Loaded {len(train_df):,} development rows from {args.train_data}.")

    if args.validate:
        run_validation_suite(train_df, Path(args.metrics_out))

    print("\nTraining final HybridFreightRateModel on 100% of development data...")
    final_model = HybridFreightRateModel(model_type="hybrid").fit(train_df)
    print(
        f"Retained {final_model.n_clean_train_:,} / {final_model.n_raw_train_:,} clean training rows "
        f"(filtered {final_model.n_raw_train_ - final_model.n_clean_train_:,} corrupted target outliers)."
    )

    out_path = Path(args.model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, out_path)
    print(f"Saved trained model artifact to {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
