from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.contracts import GATE_VERSION, SCHEMA_VERSION, VALIDATED_HORIZON_DAYS, filter_training_labels
from src.decision import (
    assert_disjoint,
    calibrate_tiered_conformal,
    cusum_daily_bias,
    online_level_recalibration,
    quantile_policy_table,
    shift_sensitivity,
)
from src import fstats as fs
from src.manifest_utils import write_manifest
from src.model import FreightRateModel


def point_summary(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    m = fs.point_metrics(y, p)
    return {
        "n": int(m["n"]),
        "MAE": round(float(m["mae"]), 2),
        "RMSE": round(float(m["rmse"]), 2),
        "bias_usd": round(float(m["bias"]), 2),
        "bias_pct": round(float(m["bias_pct"]), 3),
        "WAPE_pct": round(float(100.0 - m["score"]), 3),
        "score": round(float(m["score"]), 3),
        "MAPE_pct": round(float(m["mape_pct"]), 2),
        "within_5pct": round(float(m["within_0.05"] * 100.0), 2),
        "level_share": round(float(m["level_share"]), 3),
    }


def run_validation_suite(df: pd.DataFrame, reports_dir: Path) -> tuple[dict, dict[str, float]]:
    df = df.copy()
    df["dt"] = pd.to_datetime(df["date"])
    results: dict = {}

    # ------------------------------------------------------------------
    # 1. 4-Fold Expanding-Window 2-Month Horizon Rolling-Origin CV
    # ------------------------------------------------------------------
    print("1/6 Running 4-Fold Expanding-Window Rolling-Origin CV & Ablations...")
    # Each fold scores two calendar months. F2 (Jul 1 - Aug 31) spans 62 days, one past the serving
    # horizon, so backtest calls over these folds pass enforce_horizon=False.
    folds = [
        ("F1_JanApr_to_MayJun", "2025-04-30", "2025-05-01", "2025-06-30"),
        ("F2_JanJun_to_JulAug", "2025-06-30", "2025-07-01", "2025-08-31"),
        ("F3_JanJul_to_AugSep", "2025-07-31", "2025-08-01", "2025-09-30"),
        ("F4_JanAug_to_SepOct", "2025-08-31", "2025-09-01", "2025-10-31"),
    ]
    variants = {
        "Ridge_TPS_EB_Production": dict(),
        "Ablation_Add_HGB_Residual": dict(include_hgb_residual=True),
        "Ablation_No_Lane_EB": dict(use_lane_eb=False),
        "Ablation_No_EIV_Denoise": dict(use_eiv_train_denoise=False),
        "Ablation_With_Smearing": dict(use_smearing=True),
        "Ablation_No_Harmonics": dict(use_harmonics=False),
    }

    fold_preds: dict[str, list[np.ndarray]] = {k: [] for k in variants}
    fold_y, fold_days, fold_names = [], [], []
    fold_metrics_out: dict[str, dict] = {k: {} for k in variants}
    raw_f4_metrics = {}
    f4_detail_df = None
    f4_eb_cal_slope = {}
    prod_alpha_k = {}

    for fname, tr_end, va_s, va_e in folds:
        f_tr = df[df["dt"] <= tr_end].copy()
        f_va_raw = df[(df["dt"] >= va_s) & (df["dt"] <= va_e)].copy()
        f_va_clean = filter_training_labels(f_va_raw).clean_frame

        fold_y.append(f_va_clean["posted_rate"].to_numpy(dtype=float))
        fold_days.append(f_va_clean["date"].to_numpy())
        fold_names.append(np.full(len(f_va_clean), fname))

        for vname, vcfg in variants.items():
            mdl = FreightRateModel(**vcfg).fit(f_tr)
            pred_clean = mdl.predict(f_va_clean, strict=True, enforce_horizon=False)
            fold_preds[vname].append(pred_clean)
            fold_metrics_out[vname][fname] = point_summary(
                f_va_clean["posted_rate"].to_numpy(dtype=float), pred_clean
            )
            if vname == "Ridge_TPS_EB_Production":
                prod_alpha_k[fname] = {
                    "selected_alpha": mdl.selected_alpha_,
                    "estimated_lane_k": round(mdl.lane_k_, 3),
                }
                if fname == "F4_JanAug_to_SepOct":
                    pred_raw = mdl.predict(f_va_raw, strict=True, enforce_horizon=False)
                    raw_f4_metrics = point_summary(f_va_raw["posted_rate"].to_numpy(dtype=float), pred_raw)
                    f4_detail_df = f_va_clean.copy()
                    det = mdl.predict_with_details(f_va_clean, strict=True, enforce_horizon=False)
                    f4_detail_df["predicted_rate"] = det["predicted_rate"].to_numpy()
                    f4_detail_df["confidence_tier"] = det["confidence_tier"].to_numpy()

    # Aggregate 4-fold summaries + Paired Day-Block Bootstrap Ablation (shared day weights!)
    y_all = np.concatenate(fold_y)
    days_all = np.concatenate(fold_days)
    folds_all = np.concatenate(fold_names)
    p_prod_all = np.concatenate(fold_preds["Ridge_TPS_EB_Production"])

    cv_summary = {}
    for vname in variants:
        p_all = np.concatenate(fold_preds[vname])
        cv_summary[vname] = {
            "folds": fold_metrics_out[vname],
            "pooled_4fold": point_summary(y_all, p_all),
        }

    # EB calibration slope on F4 (Sep-Oct)
    eb_adj_f4 = np.log(fold_preds["Ridge_TPS_EB_Production"][-1]) - np.log(
        fold_preds["Ablation_No_Lane_EB"][-1]
    )
    needed_f4 = np.log(fold_y[-1]) - np.log(fold_preds["Ablation_No_Lane_EB"][-1])
    f4_eb_cal_slope = fs.calibration_slope(needed_f4, eb_adj_f4)

    ablation_ci = {}
    for vname in variants:
        if vname == "Ridge_TPS_EB_Production":
            continue
        p_alt = np.concatenate(fold_preds[vname])
        b_mae = fs.paired_block_bootstrap(days_all, y_all, p_prod_all, p_alt, "mae", folds=folds_all)
        b_rmse = fs.paired_block_bootstrap(days_all, y_all, p_prod_all, p_alt, "rmse", folds=folds_all)
        # DM test on unique-day MAE loss (using F4 non-overlapping 61 days for clean DM)
        df_dm = pd.DataFrame(
            {
                "date": fold_days[-1],
                "la": np.abs(fold_y[-1] - fold_preds["Ridge_TPS_EB_Production"][-1]),
                "lb": np.abs(fold_y[-1] - fold_preds[vname][-1]),
            }
        ).groupby("date").mean()
        dm = fs.dm_test(df_dm["la"].to_numpy(), df_dm["lb"].to_numpy())
        ablation_ci[vname] = {
            "mae_diff_alt_minus_prod": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in b_mae.items()},
            "rmse_diff_alt_minus_prod": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in b_rmse.items()},
            "f4_dm_test": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in dm.items()},
        }
        print(
            f"  Ablation {vname:28s}: dMAE={b_mae['point']:+.2f} "
            f"[{b_mae['lo']:+.2f}, {b_mae['hi']:+.2f}] | dRMSE={b_rmse['point']:+.2f} "
            f"[{b_rmse['lo']:+.2f}, {b_rmse['hi']:+.2f}]"
        )

    # Multi-seed spread check on rejected HGB challenger (5 seeds) vs deterministic Production (0 variance)
    print("2/6 Checking Seed Spread (5 seeds on HGB challenger vs 0 variance on Production)...")
    f4_tr = df[df["dt"] <= "2025-08-31"].copy()
    f4_va_c = filter_training_labels(df[df["dt"] >= "2025-09-01"]).clean_frame
    hgb_seed_res = fs.seed_spread(
        lambda s: fs.point_metrics(
            f4_va_c["posted_rate"].to_numpy(),
            FreightRateModel(include_hgb_residual=True, random_state=s).fit(f4_tr).predict(f4_va_c, strict=True),
        ),
        seeds=[0, 1, 2, 3, 4],
    )

    results["rolling_origin_cv"] = {
        "variants": cv_summary,
        "prod_hyperparams_per_fold": prod_alpha_k,
        "f4_raw_unfiltered_metrics": raw_f4_metrics,
        "f4_eb_calibration_slope": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in f4_eb_cal_slope.items()},
        "paired_block_bootstrap_ablation": ablation_ci,
        "hgb_5seed_spread_f4": {
            metric: {k: round(float(v), 4) if isinstance(v, float) else v for k, v in vals.items()}
            for metric, vals in hgb_seed_res.items()
            if metric in ("mae", "rmse", "bias_pct", "score")
        },
    }

    # ------------------------------------------------------------------
    # 2. Segment Breakdown, Horizon Bias & Input Repair Verification (F4)
    # ------------------------------------------------------------------
    print("3/6 Computing F4 Segment Tables, Horizon Bias & Input-Repair Verification...")
    assert f4_detail_df is not None
    eq_seg = fs.segment_table(f4_detail_df, "posted_rate", "predicted_rate", by="equipment")
    h_bias = fs.horizon_bias(
        f4_detail_df["date"],
        f4_detail_df["posted_rate"].to_numpy(),
        f4_detail_df["predicted_rate"].to_numpy(),
        cutoff="2025-08-31",
    )
    # Verify data-quality repair buckets on actual F4 labels!
    w_raw_f4 = pd.to_numeric(f4_detail_df["weight"], errors="coerce")
    mi_raw_f4 = pd.to_numeric(f4_detail_df["market_index"], errors="coerce")
    f4_detail_df["dq_bucket"] = np.where(
        w_raw_f4.isna(),
        "weight_missing",
        np.where(
            w_raw_f4 < 0,
            "weight_sign_flipped_repaired",
            np.where(mi_raw_f4.isna(), "market_index_missing", "clean_inputs"),
        ),
    )
    dq_seg = fs.segment_table(f4_detail_df, "posted_rate", "predicted_rate", by="dq_bucket")
    results["f4_diagnostics"] = {
        "by_equipment": eq_seg.reset_index().round(4).to_dict(orient="records"),
        "by_dq_repair_bucket": dq_seg.reset_index().round(4).to_dict(orient="records"),
        "horizon_bias_weekly": h_bias.round(4).to_dict(orient="records"),
    }

    # ------------------------------------------------------------------
    # 3. Multi-Set Unseen-City Spatial Holdout (3 Disjoint 8-City Sets incl. Hull Edges)
    # ------------------------------------------------------------------
    print("4/6 Running Multi-Set Unseen-City Spatial Holdout (3 sets including geographic edges)...")
    unseen_city_sets = {
        "Set1_Geographic_Mix": {"Baltimore", "Buffalo", "Dallas", "Fresno", "Madison", "New Orleans", "Phoenix", "Savannah"},
        "Set2_Convex_Hull_Edges": {"Boston", "Tampa", "San Francisco", "Corpus Christi", "Green Bay", "Albany", "El Paso", "Los Angeles"},
        "Set3_Midwest_South_Hubs": {"Atlanta", "Cincinnati", "Houston", "Kansas City", "Memphis", "Nashville", "Philadelphia", "St. Louis"},
    }
    spatial_out = {}
    for sname, cset in unseen_city_sets.items():
        tr_sub = f4_tr[(~f4_tr["pickup"].isin(cset)) & (~f4_tr["delivery"].isin(cset))]
        mdl_tps = FreightRateModel(use_spatial_tps=True).fit(tr_sub)
        mdl_notps = FreightRateModel(use_spatial_tps=False).fit(tr_sub)
        umask = (f4_va_c["pickup"].isin(cset) | f4_va_c["delivery"].isin(cset)).to_numpy()
        p_tps = mdl_tps.predict(f4_va_c, strict=True)
        p_notps = mdl_notps.predict(f4_va_c, strict=True)
        spatial_out[sname] = {
            "cities": sorted(cset),
            "n_unseen_rows": int(umask.sum()),
            "with_tps_all": point_summary(f4_va_c["posted_rate"].to_numpy(), p_tps),
            "with_tps_unseen_only": point_summary(f4_va_c["posted_rate"].to_numpy()[umask], p_tps[umask]),
            "without_tps_unseen_only": point_summary(f4_va_c["posted_rate"].to_numpy()[umask], p_notps[umask]),
        }
        print(
            f"  {sname:24s}: Unseen MAPE w/ TPS={spatial_out[sname]['with_tps_unseen_only']['MAPE_pct']:.2f}% "
            f"(RMSE=${spatial_out[sname]['with_tps_unseen_only']['RMSE']:.2f}) vs no-TPS "
            f"MAPE={spatial_out[sname]['without_tps_unseen_only']['MAPE_pct']:.2f}%"
        )
    results["unseen_city_spatial_holdouts"] = spatial_out

    # ------------------------------------------------------------------
    # 4. Strictly Disjoint Tiered Conformal Calibration (ID, Date & Unseen-City Disjoint!)
    # ------------------------------------------------------------------
    print("5/6 Calibrating Tiered Conformal Intervals on Strictly Disjoint Splits...")
    # Standard & missing_feature: calibrate on September (F4 month 1), test on October (F4 month 2)
    cal_std = f4_detail_df[f4_detail_df["dt"] <= "2025-09-30"].copy()
    test_std = f4_detail_df[f4_detail_df["dt"] >= "2025-10-01"].copy()
    conf_std = calibrate_tiered_conformal(cal_std, test_std, coverage=0.90)

    # Unseen-city tier: ONE model excluding ALL 8 cities; calibrate Sep on 4 cities, test Oct on OTHER 4 cities!
    cal_cities = {"Baltimore", "Dallas", "Fresno", "Savannah"}
    test_cities = {"Buffalo", "Madison", "New Orleans", "Phoenix"}
    all_8 = cal_cities | test_cities
    tr_no8 = f4_tr[(~f4_tr["pickup"].isin(all_8)) & (~f4_tr["delivery"].isin(all_8))]
    mdl_no8 = FreightRateModel().fit(tr_no8)
    f4_no8 = f4_va_c.copy()
    f4_no8["predicted_rate"] = mdl_no8.predict(f4_no8, strict=True)
    f4_no8["confidence_tier"] = "unseen_city"
    cal_uns = f4_no8[
        (f4_no8["dt"] <= "2025-09-30")
        & (f4_no8["pickup"].isin(cal_cities) | f4_no8["delivery"].isin(cal_cities))
        & (~f4_no8["pickup"].isin(test_cities))
        & (~f4_no8["delivery"].isin(test_cities))
    ].copy()
    test_uns = f4_no8[
        (f4_no8["dt"] >= "2025-10-01")
        & (f4_no8["pickup"].isin(test_cities) | f4_no8["delivery"].isin(test_cities))
        & (~f4_no8["pickup"].isin(cal_cities))
        & (~f4_no8["delivery"].isin(cal_cities))
    ].copy()
    assert_disjoint(cal_uns, test_uns, id_col="load_id", date_col="date")
    assert set(cal_cities).isdisjoint(set(test_cities))
    conf_uns = calibrate_tiered_conformal(cal_uns, test_uns, coverage=0.90)

    q_by_tier = {
        "standard": conf_std["q_by_tier"]["standard"],
        "missing_feature": conf_std["q_by_tier"].get("missing_feature", conf_std["global_log_q"]),
        "unseen_city": conf_uns["q_by_tier"]["unseen_city"],
    }
    results["tiered_conformal_90"] = {
        "standard_and_missing": conf_std,
        "unseen_city_disjoint": conf_uns,
        "deployed_q_by_tier": q_by_tier,
    }

    # ------------------------------------------------------------------
    # 5. Decision Layer: Quote Multipliers, 7-Day Recalibration, Monitoring & Fallback Audit
    # ------------------------------------------------------------------
    print("6/6 Running Decision Policy, 7-Day Online Recalibration, Monitoring & MI Fallback Audit...")
    y_f4 = f4_detail_df["posted_rate"].to_numpy(dtype=float)
    p_f4 = f4_detail_df["predicted_rate"].to_numpy(dtype=float)

    recal_out = {}
    for lag in (1, 3, 7):
        p_rec = online_level_recalibration(f4_detail_df["date"], y_f4, p_f4, window=7, lag=lag)
        recal_out[f"lag_{lag}d"] = point_summary(y_f4, p_rec)

    # Multi-cutoff audit of fallback MarketIndexForecaster evaluated ON PRICE LABELS (not proxy!)
    fallback_audit = {}
    for fname, tr_end, va_s, va_e in folds:
        f_tr = df[df["dt"] <= tr_end].copy()
        f_va_c = filter_training_labels(df[(df["dt"] >= va_s) & (df["dt"] <= va_e)]).clean_frame
        mdl = FreightRateModel().fit(f_tr)
        f_va_nomi = f_va_c.drop(columns=["market_index"])
        p_with_mi = mdl.predict(f_va_c, strict=True, enforce_horizon=False)
        p_fallback = mdl.predict(f_va_nomi, strict=True, enforce_horizon=False)
        fallback_audit[fname] = {
            "with_observed_mi": point_summary(f_va_c["posted_rate"].to_numpy(), p_with_mi),
            "fallback_mi_forecaster_only": point_summary(f_va_c["posted_rate"].to_numpy(), p_fallback),
        }

    results["decision_and_monitoring"] = {
        "quantile_quote_policy_f4": quantile_policy_table(y_f4, p_f4),
        "online_7d_recalibration_f4": {
            "uncalibrated": point_summary(y_f4, p_f4),
            **recal_out,
        },
        "wape_95_shift_sensitivity_f4": shift_sensitivity(y_f4, p_f4, score_threshold=95.0),
        "cusum_daily_bias_f4": cusum_daily_bias(f4_detail_df["date"], y_f4, p_f4, k=0.5, h=4.5),
        "mi_fallback_multi_cutoff_on_labels": fallback_audit,
    }

    # Export OOF F4 residuals for external audit
    reports_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "load_id": f4_detail_df["load_id"].values,
            "date": f4_detail_df["date"].values,
            "confidence_tier": f4_detail_df["confidence_tier"].values,
            "posted_rate": y_f4,
            "predicted_rate": np.round(p_f4, 2),
            "log_error": np.round(np.log(p_f4 / y_f4), 6),
        }
    ).to_csv(reports_dir / "oos_residuals_f4.csv", index=False)

    return results, q_by_tier


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Spotter AI Freight Rate Model (Refactored).")
    parser.add_argument("--train-data", default="data/train_test.csv")
    parser.add_argument("--model-out", default="models/freight_rate_model.joblib")
    parser.add_argument("--manifest-out", default="models/freight_rate_model.manifest.json")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--horizon-days", type=int, default=VALIDATED_HORIZON_DAYS)
    args = parser.parse_args()
    if args.horizon_days > VALIDATED_HORIZON_DAYS:
        parser.error(
            f"--horizon-days cannot exceed the serving contract horizon ({VALIDATED_HORIZON_DAYS} days); "
            "the model refuses later dates"
        )

    t0 = time.time()
    train_path = Path(args.train_data)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(train_path)
    print(f"Loaded {len(train_df):,} rows from {train_path}")

    q_by_tier = {"standard": 0.032, "missing_feature": 0.048, "unseen_city": 0.045}
    val_results: dict = {}
    if args.validate:
        val_results, q_by_tier = run_validation_suite(train_df, reports_dir)

    print("\nTraining final FreightRateModel on 100% of development data...")
    t_fit0 = time.time()
    final_model = FreightRateModel().fit(train_df)
    fit_seconds = round(time.time() - t_fit0, 3)

    # Save quarantine table & label gate diagnostics
    final_model.label_quarantine_.to_csv(reports_dir / "label_quarantine.csv", index=False)

    out_model = Path(args.model_out)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, out_model)

    cutoff_date = pd.to_datetime(train_df["date"]).max().strftime("%Y-%m-%d")
    model_meta = {
        "architecture": "EIV_Standardized_Ridge_2DTPS_VarianceComponents_LaneEB",
        "schema_version": SCHEMA_VERSION,
        "gate_version": GATE_VERSION,
        "selected_alpha": final_model.selected_alpha_,
        "inner_alpha_scores": final_model.inner_alpha_scores_,
        "estimated_lane_k": round(final_model.lane_k_, 4),
        "lane_variance_components": {k: round(float(v), 6) for k, v in final_model.lane_vc_.items()},
        "smearing_factor": final_model.smearing_,
        "n_raw_train": final_model.n_raw_train_,
        "n_clean_train": final_model.n_clean_train_,
        "label_gate_summary": final_model.label_gate_summary_,
        "train_input_gate_counts": final_model.train_input_gate_counts_,
        "final_fit_seconds_this_run": fit_seconds,
    }

    manifest = write_manifest(
        artifact_path=out_model,
        data_path=train_path,
        cutoff_date=cutoff_date,
        horizon_days=args.horizon_days,
        conformal_q_by_tier=q_by_tier,
        model_meta=model_meta,
        out_path=Path(args.manifest_out),
    )

    if args.validate:
        val_results["final_model_meta"] = model_meta
        val_results["manifest_artifact_sha256"] = manifest["artifact"]["sha256"]
        (reports_dir / "validation_metrics.json").write_text(json.dumps(val_results, indent=2))
        print(f"Saved validation metrics to {reports_dir / 'validation_metrics.json'}")

    print(
        f"Saved artifact {out_model} (sha256={manifest['artifact']['sha256'][:12]}..., "
        f"alpha={final_model.selected_alpha_}, lane_k={final_model.lane_k_:.2f}, "
        f"clean={final_model.n_clean_train_:,}/{final_model.n_raw_train_:,}, "
        f"fit={fit_seconds:.2f}s, total={time.time() - t0:.1f}s)."
    )


if __name__ == "__main__":
    main()
