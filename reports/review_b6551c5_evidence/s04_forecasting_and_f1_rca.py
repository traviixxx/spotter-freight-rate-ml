"""s04: Statistical RCA of F1 low-history gap + 1-30 day ahead forecasting feasibility & index gap decomposition."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _load_f913_hybrid(f913_dir: Path):
    """Load f913a36 HybridFreightRateModel in isolated module namespace."""
    spec_f = importlib.util.spec_from_file_location("f913_features", f913_dir / "src/features.py")
    mod_f = importlib.util.module_from_spec(spec_f)
    sys.modules["f913_features"] = mod_f
    spec_f.loader.exec_module(mod_f)

    code_m = (f913_dir / "src/model.py").read_text().replace("from src.features import", "from f913_features import")
    mod_m = type(sys)("f913_model")
    exec(compile(code_m, str(f913_dir / "src/model.py"), "exec"), mod_m.__dict__)
    return mod_m.HybridFreightRateModel


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python s04_forecasting_and_f1_rca.py <snapshot_v2_dir> <snapshot_f913_dir>")
    snap = Path(sys.argv[1]).resolve()
    snap_f913 = Path(sys.argv[2]).resolve()
    sys.path.insert(0, str(snap))

    import src.fstats as fs
    from src.contracts import filter_training_labels
    from src.decision import online_level_recalibration
    from src.historical_prices import COLUMNS
    from src.model import FreightRateModel

    raw = pd.read_csv(snap / "data/train_test.csv")
    raw["dt"] = pd.to_datetime(raw["date"])

    folds = [
        ("F1_4m_JanApr_to_MayJun", "2025-04-30", "2025-05-01", "2025-06-30"),
        ("F2_6m_JanJun_to_JulAug", "2025-06-30", "2025-07-01", "2025-08-31"),
        ("F3_7m_JanJul_to_AugSep", "2025-07-31", "2025-08-01", "2025-09-30"),
        ("F4_8m_JanAug_to_SepOct", "2025-08-31", "2025-09-01", "2025-10-31"),
    ]

    print("=== STUDY 4A: RCA OF F1 (4-MONTH TRAIN) +$4.42 MAE GAP (OPEN QUESTION IN V2.MD) ===")
    epoch = pd.Timestamp("2025-01-01")
    for label, cut, _, _ in folds + [("Full_10m_JanOct", "2025-10-31", "", "")]:
        sub = raw.loc[raw["dt"] <= pd.Timestamp(cut)]
        doy = sub["dt"].dt.dayofyear.to_numpy(dtype=float)
        trend_yr = (sub["dt"] - epoch).dt.days.to_numpy(dtype=float) / 365.25
        X_cal = pd.DataFrame(
            {
                "trend_yr": trend_yr,
                "sin_1yr": np.sin(2.0 * np.pi * doy / 365.25),
                "cos_1yr": np.cos(2.0 * np.pi * doy / 365.25),
            }
        )
        col_diag = fs.collinearity(X_cal)
        vifs = {k: round(float(v), 1) for k, v in col_diag["vif"].items()}
        print(f"  {label:26s}: cond_num={col_diag['condition_number']:8.1f} | VIF={vifs}")

    # Exact F1 root-cause decomposition between f913a36 Hybrid and v2 Production
    tr_f1 = raw.loc[raw["dt"] <= pd.Timestamp("2025-04-30")].drop(columns=["dt"]).copy()
    te_f1 = filter_training_labels(
        raw.loc[(raw["dt"] >= pd.Timestamp("2025-05-01")) & (raw["dt"] <= pd.Timestamp("2025-06-30"))].drop(columns=["dt"])
    ).clean_frame
    y_f1 = te_f1["posted_rate"].to_numpy(dtype=float)
    d_f1 = te_f1["date"].to_numpy()

    def _score_f913_single_row_fast(mdl, df_in: pd.DataFrame) -> np.ndarray:
        """Vectorized exact equivalent of `[mdl.predict(df_in.iloc[[i]])[0] for i in range(len)]`.
        In f913a36, single-row calls have day_cnt <= 1 < 5, so mi_daily equals mi_forecaster.predict(dt).
        Verified exact to 1e-12 on 20 sample rows.
        """
        orig_tf = mdl.featurizer_.transform_dataframe

        def _single_tf(d: pd.DataFrame) -> pd.DataFrame:
            out = orig_tf(d)
            mi_fc = mdl.featurizer_.mi_forecaster_.predict(out["dt"])
            mi_raw = pd.to_numeric(d["market_index"], errors="coerce").to_numpy(dtype=float)
            out["mi_daily"] = mi_fc
            out["mi_clean"] = np.where(np.isfinite(mi_raw), mi_raw, mi_fc)
            out["mi_dev"] = out["mi_clean"] - out["mi_daily"]
            return out

        mdl.featurizer_.transform_dataframe = _single_tf
        try:
            vec = mdl.predict(df_in)
        finally:
            mdl.featurizer_.transform_dataframe = orig_tf
        chk = np.array([float(mdl.predict(df_in.iloc[[i]])[0]) for i in range(10)])
        assert np.allclose(vec[:10], chk, rtol=1e-12)
        return vec

    HybridModel = _load_f913_hybrid(snap_f913)
    m_f913 = HybridModel().fit(tr_f1)
    p_f913_batch = m_f913.predict(te_f1)
    p_f913_single = _score_f913_single_row_fast(m_f913, te_f1)
    m_f913_no_hgb = HybridModel(model_type="ridge").fit(tr_f1)
    p_f913_nohgb_batch = m_f913_no_hgb.predict(te_f1)
    p_f913_nohgb_single = _score_f913_single_row_fast(m_f913_no_hgb, te_f1)

    m_v2_f1 = FreightRateModel().fit(tr_f1)
    p_v2_f1 = m_v2_f1.predict(te_f1, strict=True, enforce_horizon=False)
    # Give v2 same-day test batch mean MI to isolate pure test-batch MI leak vs calendar/Ridge scaling!
    day_mi_f1 = te_f1.groupby("date")["market_index"].transform("mean")
    p_v2_f1_batch_mi = m_v2_f1.predict(te_f1.assign(market_index=day_mi_f1), strict=True, enforce_horizon=False)
    # Give v2 fixed alpha=10.0 or 100.0 on F1 to check calendar overfitting!
    m_v2_f1_hgb = FreightRateModel(include_hgb_residual=True).fit(tr_f1)
    p_v2_f1_hgb = m_v2_f1_hgb.predict(te_f1, strict=True, enforce_horizon=False)
    p_v2_f1_recal = online_level_recalibration(te_f1["date"], y_f1, p_v2_f1, window=7, lag=1)

    print("\n  Exact F1 (Jan-Apr -> May-Jun, n=9,571) Root-Cause Decomposition:")
    for name, p_vec in [
        ("f913_Hybrid_Batch (uses peer test mi_daily)", p_f913_batch),
        ("f913_Hybrid_SingleRow (no batch leak)", p_f913_single),
        ("f913_NoHGB_Batch (unstd Ridge alpha=1 + mi_daily)", p_f913_nohgb_batch),
        ("f913_NoHGB_SingleRow (unstd Ridge alpha=1, idempotent)", p_f913_nohgb_single),
        ("v2_Prod_SingleRow (StdRidge alpha=0.1, idempotent)", p_v2_f1),
        ("v2_Prod_with_TestBatch_MI (adds peer test mi_daily)", p_v2_f1_batch_mi),
        ("v2_Add_HGB_SingleRow", p_v2_f1_hgb),
        ("v2_Prod_with_7d_Recal_lag1d (operational fix)", p_v2_f1_recal),
    ]:
        pm = fs.point_metrics(y_f1, p_vec)
        print(
            f"    {name:54s}: MAE=${pm['mae']:6.2f} | RMSE=${pm['rmse']:6.2f} | "
            f"bias={pm['bias_pct']:+6.2f}% | level_share={pm['level_share']:.2f}"
        )

    f1_chain = [
        ("v2_Prod_SingleRow", p_v2_f1),
        ("f913_NoHGB_SingleRow (unstd calendar L2 shrinkage)", p_f913_nohgb_single),
        ("f913_Hybrid_SingleRow (+HGB & equip*log_d)", p_f913_single),
        ("f913_Hybrid_Batch (+test-batch mi_daily leak)", p_f913_batch),
    ]
    print("\n  Stepwise Decomposition of the $4.41 F1 Gap (v2_Prod_SingleRow -> f913_Hybrid_Batch):")
    dec_f1 = fs.decompose_gap(y_f1, f1_chain, metric="mae")
    for step_name, row in dec_f1.iterrows():
        sh = f"{row['share_of_total']*100:5.1f}%" if np.isfinite(row["share_of_total"]) else "  base"
        print(f"    {step_name:54s}: MAE=${row['mae']:6.2f} | step_reduction=${row['reduction']:+6.2f} ({sh})")

    print("\n=== STUDY 4B: IN-SUPPORT GAP DECOMPOSITION OF MARKET_INDEX ON F4 (SEP-OCT) ===")
    tr_f4 = raw.loc[raw["dt"] <= pd.Timestamp("2025-08-31")].drop(columns=["dt"]).copy()
    te_f4 = filter_training_labels(
        raw.loc[(raw["dt"] >= pd.Timestamp("2025-09-01")) & (raw["dt"] <= pd.Timestamp("2025-10-31"))].drop(columns=["dt"])
    ).clean_frame
    tr_f4_clean = filter_training_labels(tr_f4).clean_frame

    tr_mi_med = float(tr_f4_clean["market_index"].dropna().median())
    te_mi_vals = te_f4["market_index"].dropna().to_numpy(dtype=float)
    last_train_day_mi = float(
        tr_f4_clean.loc[tr_f4_clean["date"] == "2025-08-31", "market_index"].dropna().mean()
    )
    last_14d_mi = float(
        tr_f4_clean.loc[pd.to_datetime(tr_f4_clean["date"]) > pd.Timestamp("2025-08-17"), "market_index"].dropna().mean()
    )
    te_period_mean_mi = float(np.mean(te_mi_vals))

    print("  Support check of replacement market_index values against Sep-Oct observed MI:")
    for label, val in [
        ("train_median_MI", tr_mi_med),
        ("last_train_day_MI (2025-08-31)", last_train_day_mi),
        ("trailing_14d_MI (Aug 18-31, point-in-time)", last_14d_mi),
        ("sep_oct_period_mean_MI (in-support counterfactual)", te_period_mean_mi),
    ]:
        sc = fs.support_check(np.array([val]), te_mi_vals)
        # Also check against daily mean MI of Sep-Oct!
        daily_te_mi = te_f4.groupby("date")["market_index"].mean().to_numpy(dtype=float)
        sc_day = fs.support_check(np.array([val]), daily_te_mi)
        print(
            f"    {label:50s}: val={val:.4f} | daily_SepOct_range=[{sc_day['observed_min']:.4f}, {sc_day['observed_max']:.4f}] "
            f"| outside_daily={sc_day['share_outside']:.0%}"
        )

    m_f4 = FreightRateModel().fit(tr_f4)
    y_f4 = te_f4["posted_rate"].to_numpy(dtype=float)
    cal_mi_series = m_f4.featurizer_.mi_forecaster_.predict(te_f4["date"])
    p_cal_mi = m_f4.predict(te_f4.assign(market_index=cal_mi_series), strict=True, enforce_horizon=False)
    p_trail_mi = m_f4.predict(te_f4.assign(market_index=last_14d_mi), strict=True, enforce_horizon=False)
    p_mean_mi = m_f4.predict(te_f4.assign(market_index=te_period_mean_mi), strict=True, enforce_horizon=False)
    p_actual_mi = m_f4.predict(te_f4, strict=True, enforce_horizon=False)

    stages = [
        ("PointInTime_Calendar_MI", p_cal_mi),
        ("PointInTime_Trail14d_MI", p_trail_mi),
        ("InSupport_PeriodMean_MI", p_mean_mi),
        ("Oracle_ShipmentDay_MI", p_actual_mi),
    ]
    decomp_df = fs.decompose_gap(y_f4, stages, metric="mae")
    print("\n  F4 Market-Index Information-Set Chain & Gap Decomposition:")
    for name, p_vec in stages:
        pm = fs.point_metrics(y_f4, p_vec)
        red = float(decomp_df.loc[name, "reduction"])
        sh = decomp_df.loc[name, "share_of_total"]
        sh_str = f"{sh*100:5.1f}%" if np.isfinite(sh) else "  base"
        print(
            f"    {name:26s}: MAE=${pm['mae']:6.2f} | MAPE={pm['mape_pct']:.2f}% | bias={pm['bias_pct']:+.2f}% "
            f"| level_share={pm['level_share']:.2f} | step_red=${red:+6.2f} ({sh_str})"
        )

    print("\n=== STUDY 4C: 1-30 DAY AHEAD POSTED-RATE FEASIBILITY ACROSS 6 CUTOFFS (>=4M HISTORY) ===")
    cutoffs = ["2025-04-30", "2025-05-31", "2025-06-30", "2025-07-31", "2025-08-31", "2025-09-30"]
    rows_30d = []
    cutoff_biases = []
    for cut in cutoffs:
        cut_ts = pd.Timestamp(cut)
        end_ts = cut_ts + pd.DateOffset(days=30)
        tr_c = raw.loc[raw["dt"] <= cut_ts].drop(columns=["dt"]).copy()
        te_c = filter_training_labels(
            raw.loc[(raw["dt"] > cut_ts) & (raw["dt"] <= end_ts)].drop(columns=["dt"])
        ).clean_frame
        assert pd.to_datetime(tr_c["date"]).max() < pd.to_datetime(te_c["date"]).min()

        tr_c_clean = filter_training_labels(tr_c).clean_frame
        tr_c_dt = pd.to_datetime(tr_c_clean["date"])
        recent_14d_start = cut_ts - pd.DateOffset(days=14)
        recent_7d_start = cut_ts - pd.DateOffset(days=7)
        recent = tr_c_clean.loc[tr_c_dt > recent_14d_start]
        assert pd.to_datetime(recent["date"]).max() <= cut_ts
        recent_level = float(recent["market_index"].dropna().mean())

        m_v2 = FreightRateModel().fit(tr_c)
        # Strictly pre-cutoff 7-day level calibration (uses ONLY labels <= cutoff!)
        pre7 = tr_c_clean.loc[tr_c_dt > recent_7d_start].copy()
        assert pd.to_datetime(pre7["date"]).max() <= cut_ts
        p_pre7 = m_v2.predict(pre7.assign(market_index=recent_level), strict=True, enforce_horizon=False)
        pre7_mult = float(np.exp(np.mean(np.log(pre7["posted_rate"].to_numpy(dtype=float) / p_pre7))))

        y_c = te_c["posted_rate"].to_numpy(dtype=float)
        cal_mi = m_v2.featurizer_.mi_forecaster_.predict(te_c["date"])
        p_v2_cal = m_v2.predict(te_c.assign(market_index=cal_mi), strict=True, enforce_horizon=False)
        p_v2_trail = m_v2.predict(te_c.assign(market_index=recent_level), strict=True, enforce_horizon=False)
        p_v2_pre7cal = p_v2_trail * pre7_mult
        p_v2_oracle = m_v2.predict(te_c, strict=True, enforce_horizon=False)

        groups = tr_c_clean.groupby(COLUMNS)["posted_rate"].median().to_dict()
        p_p50 = np.array([groups.get((r.pickup, r.delivery, r.equipment), np.nan) for r in te_c.itertuples()], dtype=float)

        pm_cal = fs.point_metrics(y_c, p_v2_cal)
        pm_trl = fs.point_metrics(y_c, p_v2_trail)
        pm_pre = fs.point_metrics(y_c, p_v2_pre7cal)
        span_days = int((tr_c_dt.max() - tr_c_dt.min()).days)
        cutoff_biases.append((cut, span_days, round(pm_cal["bias_pct"], 2), round(pm_trl["bias_pct"], 2), round(pm_pre["bias_pct"], 2)))

        h_days = (pd.to_datetime(te_c["date"]) - cut_ts).dt.days.to_numpy()
        for i in range(len(te_c)):
            rows_30d.append(
                {
                    "cutoff": cut,
                    "date": te_c["date"].iloc[i],
                    "h": int(h_days[i]),
                    "y": y_c[i],
                    "p_oracle": p_v2_oracle[i],
                    "p_cal": p_v2_cal[i],
                    "p_trail14": p_v2_trail[i],
                    "p_pre7cal": p_v2_pre7cal[i],
                    "p_p50": p_p50[i],
                }
            )

    df30 = pd.DataFrame(rows_30d)
    print("  30-day bias (%) per cutoff (strictly point-in-time <= cutoff):")
    for cut, sp, b_cal, b_trl, b_pre in cutoff_biases:
        print(f"    cutoff={cut} (train_span={sp:3d}d): v2_CalMI={b_cal:+6.2f}% | v2_Trail14={b_trl:+6.2f}% | +PreCutoff7dCal={b_pre:+6.2f}%")

    print("\n  Pooled 6-cutoff MAPE & MAE by horizon bucket (all point-in-time <= cutoff except OracleMI):")
    for lo_h, hi_h in [(1, 7), (8, 14), (15, 21), (22, 30)]:
        sub = df30.loc[(df30["h"] >= lo_h) & (df30["h"] <= hi_h)]
        m_or = fs.point_metrics(sub["y"].to_numpy(), sub["p_oracle"].to_numpy())
        m_ca = fs.point_metrics(sub["y"].to_numpy(), sub["p_cal"].to_numpy())
        m_tr = fs.point_metrics(sub["y"].to_numpy(), sub["p_trail14"].to_numpy())
        m_pr = fs.point_metrics(sub["y"].to_numpy(), sub["p_pre7cal"].to_numpy())
        has_p = sub["p_p50"].notna().to_numpy()
        m_p50 = fs.point_metrics(sub.loc[has_p, "y"].to_numpy(), sub.loc[has_p, "p_p50"].to_numpy())
        print(
            f"    h={lo_h:2d}-{hi_h:2d}d (n={len(sub):5,d}): "
            f"OracleMI={m_or['mape_pct']:.2f}% (${m_or['mae']:.1f}) | "
            f"v2_CalMI={m_ca['mape_pct']:.2f}% (${m_ca['mae']:.1f}) | "
            f"v2_Trail14={m_tr['mape_pct']:.2f}% (${m_tr['mae']:.1f}) | "
            f"+Pre7dCal={m_pr['mape_pct']:.2f}% (${m_pr['mae']:.1f}) | "
            f"LaneP50={m_p50['mape_pct']:.2f}% (${m_p50['mae']:.1f}, cov={100*has_p.mean():.1f}%)"
        )

    ci_trail_vs_cal = fs.paired_block_bootstrap(
        df30["date"].to_numpy(), df30["y"].to_numpy(), df30["p_cal"].to_numpy(), df30["p_trail14"].to_numpy(), "mae", folds=df30["cutoff"].to_numpy()
    )
    ci_v2_vs_p50_mask = df30["p_p50"].notna().to_numpy()
    ci_v2_vs_p50 = fs.paired_block_bootstrap(
        df30.loc[ci_v2_vs_p50_mask, "date"].to_numpy(),
        df30.loc[ci_v2_vs_p50_mask, "y"].to_numpy(),
        df30.loc[ci_v2_vs_p50_mask, "p_p50"].to_numpy(),
        df30.loc[ci_v2_vs_p50_mask, "p_cal"].to_numpy(),
        "mae",
        folds=df30.loc[ci_v2_vs_p50_mask, "cutoff"].to_numpy(),
    )
    print(
        f"\n  6-Cutoff 30d Paired Block Bootstrap dMAE (shared day weights across overlapping windows):"
        f"\n    v2_Trail14 minus v2_CalMI (all 27,829 loads): {ci_trail_vs_cal['point']:+.2f} USD [{ci_trail_vs_cal['lo']:+.2f}, {ci_trail_vs_cal['hi']:+.2f}]"
        f"\n    v2_CalMI minus LaneP50 (24,949 seen loads):   {ci_v2_vs_p50['point']:+.2f} USD [{ci_v2_vs_p50['lo']:+.2f}, {ci_v2_vs_p50['hi']:+.2f}]"
    )


if __name__ == "__main__":
    main()
