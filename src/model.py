from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from src.contracts import filter_training_labels
from src.features import FreightFeatureProcessor
from src.quote_decisions import sales_decisions


def estimate_variance_components(groups: np.ndarray, values: np.ndarray) -> dict[str, float]:
    """One-way random-effects ANOVA method-of-moments variance decomposition.

    Returns sigma2 (within-group variance), tau2 (between-group variance),
    and empirical-Bayes shrinkage k = sigma2 / tau2.
    """
    df = pd.DataFrame({"g": groups, "v": np.asarray(values, dtype=float)})
    stats = df.groupby("g", observed=True)["v"].agg(["count", "mean", "var"])
    n_i = stats["count"].to_numpy(dtype=float)
    means = stats["mean"].to_numpy(dtype=float)
    vars_ = stats["var"].fillna(0.0).to_numpy(dtype=float)
    N = float(n_i.sum())
    G = len(stats)
    if G <= 1 or N <= G:
        return {"sigma2": float(np.var(values)), "tau2": 0.0, "k": 10.0, "n_groups": float(G)}
    grand = float((n_i * means).sum() / N)
    ss_within = float(((n_i - 1.0) * vars_).sum())
    ms_within = ss_within / (N - G)
    ss_between = float((n_i * (means - grand) ** 2).sum())
    ms_between = ss_between / (G - 1.0)
    n0 = (N - float((n_i**2).sum()) / N) / (G - 1.0)
    tau2 = max(0.0, (ms_between - ms_within) / max(n0, 1e-9))
    k = float(ms_within / tau2) if tau2 > 1e-12 else 1e6
    return {"sigma2": float(ms_within), "tau2": float(tau2), "k": k, "n_groups": float(G)}


class FreightRateModel:
    """Refactored Freight Rate Pricing Model following forecast-skills principles.

    Default production architecture (proven optimal via 4-fold paired day-block
    bootstrap ablation):
    - Training label hygiene gate (relative 6-MAD log-residual filter + quarantine log).
    - Serving input contract gate (refuses malformed loads per row without crashing batches).
    - Stage 1: Standardized, inner-temporal-tuned Log-Rate Ridge Regression with EIV
      train-only market_index denoising (100% single-row idempotent at serving) and
      2D Thin-Plate Spline (RBFInterpolator) spatial city generalization.
    - Stage 2 (Empirical Bayes Lane Shrinkage): Shrinkage parameter `k = sigma2 / tau2`
      estimated directly from 5-fold OOF residuals via variance components.
    - Optional residual GBDT (`include_hgb_residual=True`) & smearing (`use_smearing=True`)
      retained strictly for transparent ablation benchmarking.
    """

    ALPHA_GRID = (0.1, 1.0, 10.0, 100.0)

    def __init__(
        self,
        clean_labels: bool = True,
        use_spatial_tps: bool = True,
        use_lane_eb: bool = True,
        use_harmonics: bool = True,
        use_eoq: bool = True,
        use_eiv_train_denoise: bool = True,
        include_hgb_residual: bool = False,
        use_smearing: bool = False,
        tps_smoothing: float = 0.005,
        n_oof_splits: int = 5,
        random_state: int = 42,
    ) -> None:
        self.clean_labels = clean_labels
        self.use_spatial_tps = use_spatial_tps
        self.use_lane_eb = use_lane_eb
        self.use_harmonics = use_harmonics
        self.use_eoq = use_eoq
        self.use_eiv_train_denoise = use_eiv_train_denoise
        self.include_hgb_residual = include_hgb_residual
        self.use_smearing = use_smearing
        self.tps_smoothing = tps_smoothing
        self.n_oof_splits = n_oof_splits
        self.random_state = random_state

    def _fit_stage1(
        self,
        proc: pd.DataFrame,
        X_struct: np.ndarray,
        y_log: np.ndarray,
        pickups: list[str],
        deliveries: list[str],
        alpha: float,
    ) -> dict:
        p_idx = {c: i for i, c in enumerate(pickups)}
        d_idx = {c: i for i, c in enumerate(deliveries)}
        P_mat = np.zeros((len(proc), len(pickups)))
        D_mat = np.zeros((len(proc), len(deliveries)))
        pm = proc["pickup"].map(p_idx)
        dm = proc["delivery"].map(d_idx)
        P_mat[np.where(pm.notna())[0], pm[pm.notna()].astype(int).to_numpy()] = 1.0
        D_mat[np.where(dm.notna())[0], dm[dm.notna()].astype(int).to_numpy()] = 1.0

        reg = Ridge(alpha=alpha).fit(np.hstack([X_struct, P_mat, D_mat]), y_log)
        n_s, n_p = X_struct.shape[1], len(pickups)
        struct_coef = reg.coef_[:n_s].copy()
        p_fe = reg.coef_[n_s : n_s + n_p].copy()
        d_fe = reg.coef_[n_s + n_p :].copy()

        p_mean, d_mean = float(p_fe.mean()), float(d_fe.mean())
        intercept = float(reg.intercept_ + p_mean + d_mean)
        p_fe -= p_mean
        d_fe -= d_mean

        p_coords = (
            proc[["pickup", "pickup_lat", "pickup_lon"]]
            .drop_duplicates("pickup")
            .set_index("pickup")
            .reindex(pickups)
        )
        d_coords = (
            proc[["delivery", "delivery_lat", "delivery_lon"]]
            .drop_duplicates("delivery")
            .set_index("delivery")
            .reindex(deliveries)
        )
        # Fallback if any city absent from sub-fold
        p_xy = np.column_stack(
            [
                p_coords["pickup_lat"].fillna(pd.Series(self.featurizer_.city_lat_)).to_numpy(),
                p_coords["pickup_lon"].fillna(pd.Series(self.featurizer_.city_lon_)).to_numpy() * 0.81,
            ]
        )
        d_xy = np.column_stack(
            [
                d_coords["delivery_lat"].fillna(pd.Series(self.featurizer_.city_lat_)).to_numpy(),
                d_coords["delivery_lon"].fillna(pd.Series(self.featurizer_.city_lon_)).to_numpy() * 0.81,
            ]
        )
        tps_p = RBFInterpolator(p_xy, p_fe, kernel="thin_plate_spline", smoothing=self.tps_smoothing)
        tps_d = RBFInterpolator(d_xy, d_fe, kernel="thin_plate_spline", smoothing=self.tps_smoothing)

        return {
            "intercept": intercept,
            "struct_coef": struct_coef,
            "p_fe_map": dict(zip(pickups, p_fe)),
            "d_fe_map": dict(zip(deliveries, d_fe)),
            "tps_p": tps_p,
            "tps_d": tps_d,
        }

    def _predict_stage1(
        self, proc: pd.DataFrame, X_struct: np.ndarray, s1: dict
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        base = s1["intercept"] + X_struct @ s1["struct_coef"]
        xy_p = np.column_stack([proc["pickup_lat"].to_numpy(), proc["pickup_lon"].to_numpy() * 0.81])
        xy_d = np.column_stack([proc["delivery_lat"].to_numpy(), proc["delivery_lon"].to_numpy() * 0.81])
        tps_p = s1["tps_p"](xy_p) if self.use_spatial_tps else np.zeros(len(proc))
        tps_d = s1["tps_d"](xy_d) if self.use_spatial_tps else np.zeros(len(proc))

        p_seen = np.array([s1["p_fe_map"].get(c, np.nan) for c in proc["pickup"]], dtype=float)
        d_seen = np.array([s1["d_fe_map"].get(c, np.nan) for c in proc["delivery"]], dtype=float)
        p_eff = np.where(np.isnan(p_seen), tps_p, p_seen)
        d_eff = np.where(np.isnan(d_seen), tps_d, d_seen)
        return base + p_eff + d_eff, tps_p, tps_d, p_eff, d_eff

    def _tree_matrix(
        self, proc: pd.DataFrame, tps_p: np.ndarray, tps_d: np.ndarray, s1_pred: np.ndarray
    ) -> np.ndarray:
        return np.column_stack(
            [
                proc["distance"].to_numpy(dtype=float),
                np.log(proc["distance"].to_numpy(dtype=float)),
                proc["pickup_lat"].to_numpy(dtype=float),
                proc["pickup_lon"].to_numpy(dtype=float),
                proc["delivery_lat"].to_numpy(dtype=float),
                proc["delivery_lon"].to_numpy(dtype=float),
                proc["dlat"].to_numpy(dtype=float),
                proc["dlon"].to_numpy(dtype=float),
                proc["w_clean"].to_numpy(dtype=float),
                proc["w_missing"].to_numpy(dtype=float),
                proc["mi_feat"].to_numpy(dtype=float),
                proc["is_flatbed"].to_numpy(dtype=float),
                proc["is_reefer"].to_numpy(dtype=float),
                proc["dow"].to_numpy(dtype=float),
                proc["eoq_ramp"].to_numpy(dtype=float),
                tps_p,
                tps_d,
                s1_pred,
            ]
        )

    def fit(self, df: pd.DataFrame) -> FreightRateModel:
        # 1. Training label hygiene gate
        self.n_raw_train_ = int(len(df))
        if self.clean_labels:
            lg = filter_training_labels(df)
            train_df = lg.clean_frame
            self.label_gate_summary_ = lg.summary
            self.label_quarantine_ = lg.quarantine
        else:
            train_df = df.copy().reset_index(drop=True)
            self.label_gate_summary_ = {"n_total": len(df), "n_kept": len(df), "n_quarantined": 0}
            self.label_quarantine_ = pd.DataFrame()

        # 2. Fit serving-parity feature processor
        self.featurizer_ = FreightFeatureProcessor(
            use_harmonics=self.use_harmonics,
            use_eoq=self.use_eoq,
            use_eiv_train_denoise=self.use_eiv_train_denoise,
        ).fit(train_df)

        gate = self.featurizer_.gate_inputs(train_df, strict=False, enforce_horizon=False)
        self.train_input_gate_counts_ = gate.rule_counts
        valid_df = gate.frame.loc[gate.valid_mask].reset_index(drop=True)
        proc, X_struct = self.featurizer_.transform_valid(valid_df, is_train=True)
        y_log = np.log(valid_df["posted_rate"].to_numpy(dtype=float))
        self.n_clean_train_ = int(len(proc))

        pickups = sorted(proc["pickup"].unique())
        deliveries = sorted(proc["delivery"].unique())

        # 3. Inner temporal alpha selection (strictly inside training dates, no outer leakage)
        unique_dts = np.sort(proc["dt"].unique())
        cut_dt = unique_dts[int(len(unique_dts) * 0.8)]
        in_tr = (proc["dt"] <= cut_dt).to_numpy()
        in_va = ~in_tr
        assert pd.Timestamp(proc.loc[in_tr, "dt"].max()) < pd.Timestamp(proc.loc[in_va, "dt"].min())

        best_alpha = 1.0
        best_mae = float("inf")
        self.inner_alpha_scores_: dict[float, float] = {}
        for alpha in self.ALPHA_GRID:
            s1_in = self._fit_stage1(
                proc.loc[in_tr].reset_index(drop=True),
                X_struct[in_tr],
                y_log[in_tr],
                pickups,
                deliveries,
                alpha=alpha,
            )
            p_in, _, _, _, _ = self._predict_stage1(proc.loc[in_va].reset_index(drop=True), X_struct[in_va], s1_in)
            mae_in = float(np.mean(np.abs(valid_df.loc[in_va, "posted_rate"].to_numpy() - np.exp(p_in))))
            self.inner_alpha_scores_[alpha] = round(mae_in, 4)
            if mae_in < best_mae:
                best_mae = mae_in
                best_alpha = alpha
        self.selected_alpha_ = float(best_alpha)

        # 4. Fit full Stage 1 + 5-fold OOF residuals for variance-components EB (& optional HGB)
        self.stage1_ = self._fit_stage1(proc, X_struct, y_log, pickups, deliveries, alpha=self.selected_alpha_)

        kf = KFold(n_splits=self.n_oof_splits, shuffle=True, random_state=self.random_state)
        oof_s1 = np.zeros(len(proc))
        oof_tps_p = np.zeros(len(proc))
        oof_tps_d = np.zeros(len(proc))
        for tr_i, va_i in kf.split(proc):
            s1_f = self._fit_stage1(
                proc.iloc[tr_i].reset_index(drop=True),
                X_struct[tr_i],
                y_log[tr_i],
                pickups,
                deliveries,
                alpha=self.selected_alpha_,
            )
            p_v, tp_v, td_v, _, _ = self._predict_stage1(proc.iloc[va_i].reset_index(drop=True), X_struct[va_i], s1_f)
            oof_s1[va_i] = p_v
            oof_tps_p[va_i] = tp_v
            oof_tps_d[va_i] = td_v

        res_s1_oof = y_log - oof_s1
        oof_s2 = np.zeros(len(proc))
        self.hgb_ = None
        if self.include_hgb_residual:
            Xt_oof = self._tree_matrix(proc, oof_tps_p, oof_tps_d, oof_s1)
            for tr_i, va_i in kf.split(proc):
                h_f = HistGradientBoostingRegressor(
                    max_iter=200,
                    learning_rate=0.03,
                    max_leaf_nodes=31,
                    min_samples_leaf=50,
                    l2_regularization=10.0,
                    random_state=self.random_state,
                ).fit(Xt_oof[tr_i], res_s1_oof[tr_i])
                oof_s2[va_i] = h_f.predict(Xt_oof[va_i])
            self.hgb_ = HistGradientBoostingRegressor(
                max_iter=200,
                learning_rate=0.03,
                max_leaf_nodes=31,
                min_samples_leaf=50,
                l2_regularization=10.0,
                random_state=self.random_state,
            ).fit(Xt_oof, res_s1_oof)

        rem_oof = y_log - (oof_s1 + oof_s2)

        # 5. Data-driven Empirical Bayes Lane Shrinkage via ANOVA variance components
        if self.use_lane_eb:
            lanes = (proc["pickup"].astype(str) + "->" + proc["delivery"].astype(str)).to_numpy()
            vc = estimate_variance_components(lanes, rem_oof)
            self.lane_vc_ = vc
            self.lane_k_ = float(np.clip(vc["k"], 0.5, 50.0))
            grp = pd.DataFrame({"lane": lanes, "r": rem_oof}).groupby("lane")["r"].agg(["count", "mean"])
            self.lane_eb_map_ = ((grp["count"] / (grp["count"] + self.lane_k_)) * grp["mean"]).to_dict()
            cnt = pd.Series(lanes).map(grp["count"]).to_numpy(dtype=float)
            sm = pd.Series(lanes).map(grp["mean"]).to_numpy(dtype=float) * cnt
            loo_lane = np.where(cnt > 1.0, (sm - rem_oof) / (cnt - 1.0 + self.lane_k_), 0.0)
            final_oof_res = rem_oof - loo_lane
        else:
            self.lane_vc_ = {}
            self.lane_k_ = float("nan")
            self.lane_eb_map_ = {}
            final_oof_res = rem_oof

        self.smearing_ = float(np.mean(np.exp(final_oof_res))) if self.use_smearing else 1.0
        self.oof_log_residuals_ = final_oof_res
        return self

    def predict_with_details(
        self,
        df: pd.DataFrame,
        strict: bool = False,
        external_mi_by_date: dict[str, float] | None = None,
        conformal_q_by_tier: dict[str, float] | None = None,
        enforce_horizon: bool = True,
    ) -> pd.DataFrame:
        """Predict with full contract status, confidence tier, optional conformal bands, and price breakdown.

        Rows dated more than VALIDATED_HORIZON_DAYS after the last training date are rejected
        (INPUT_DATE_BEYOND_HORIZON). Pass `enforce_horizon=False` only for backtests and diagnostics.
        """
        gate = self.featurizer_.gate_inputs(df, strict=strict, enforce_horizon=enforce_horizon)
        n = len(df)
        preds = np.full(n, np.nan, dtype=float)
        tiers = np.full(n, "rejected", dtype=object)
        factors: dict[str, np.ndarray] = {
            k: np.full(n, np.nan, dtype=float)
            for k in (
                "factor_base",
                "factor_distance",
                "factor_weight",
                "factor_equipment",
                "factor_market_index",
                "factor_calendar",
                "factor_cities",
                "factor_lane",
            )
        }

        valid_idx = np.where(gate.valid_mask)[0]
        if len(valid_idx) > 0:
            valid_df = gate.frame.loc[gate.valid_mask].reset_index(drop=True)
            proc, X_struct = self.featurizer_.transform_valid(
                valid_df, is_train=False, external_mi_by_date=external_mi_by_date
            )
            s1_pred, tps_p, tps_d, p_eff, d_eff = self._predict_stage1(proc, X_struct, self.stage1_)
            s2_pred = (
                self.hgb_.predict(self._tree_matrix(proc, tps_p, tps_d, s1_pred))
                if self.hgb_ is not None
                else np.zeros(len(proc))
            )
            if self.use_lane_eb:
                lanes = proc["pickup"].astype(str) + "->" + proc["delivery"].astype(str)
                lane_adj = lanes.map(self.lane_eb_map_).fillna(0.0).to_numpy(dtype=float)
            else:
                lane_adj = np.zeros(len(proc))

            log_pred = s1_pred + s2_pred + lane_adj
            preds[valid_idx] = self.smearing_ * np.exp(log_pred)
            tiers[valid_idx] = proc["confidence_tier"].to_numpy()

            # Multiplicative price decomposition from additive log-Stage 1 terms
            coef = self.stage1_["struct_coef"]
            sl = self.featurizer_.group_slices_
            factors["factor_base"][valid_idx] = self.smearing_ * np.exp(self.stage1_["intercept"])
            factors["factor_distance"][valid_idx] = np.exp(X_struct[:, sl["distance"]] @ coef[sl["distance"]])
            factors["factor_weight"][valid_idx] = np.exp(
                X_struct[:, sl["weight"]] @ coef[sl["weight"]]
                + X_struct[:, sl["weight_flags"]] @ coef[sl["weight_flags"]]
            )
            factors["factor_equipment"][valid_idx] = np.exp(X_struct[:, sl["equipment"]] @ coef[sl["equipment"]])
            factors["factor_market_index"][valid_idx] = np.exp(
                X_struct[:, sl["market_index"]] @ coef[sl["market_index"]]
                + X_struct[:, sl["mi_flags"]] @ coef[sl["mi_flags"]]
            )
            factors["factor_calendar"][valid_idx] = np.exp(
                X_struct[:, sl["calendar_cont"]] @ coef[sl["calendar_cont"]]
                + X_struct[:, sl["calendar_flags"]] @ coef[sl["calendar_flags"]]
            )
            factors["factor_cities"][valid_idx] = np.exp(
                p_eff + d_eff + X_struct[:, sl["direction"]] @ coef[sl["direction"]]
            )
            factors["factor_lane"][valid_idx] = np.exp(lane_adj + s2_pred)

        status = [
            "REJECTED" if len(rej) > 0 else ("OK_WITH_FLAGS" if len(warn) > 0 else "OK")
            for rej, warn in zip(gate.reject_reasons, gate.warning_flags)
        ]
        res = pd.DataFrame(
            {
                "predicted_rate": preds,
                "status": status,
                "confidence_tier": tiers,
                "reject_reasons": [";".join(r) for r in gate.reject_reasons],
                "warning_flags": [";".join(w) for w in gate.warning_flags],
            }
        )
        if conformal_q_by_tier is not None:
            default_q = conformal_q_by_tier.get("standard", 0.04)
            q_vec = np.array([conformal_q_by_tier.get(t, default_q) for t in tiers], dtype=float)
            res["band_lo_90"] = np.where(np.isfinite(preds), preds * np.exp(-q_vec), np.nan)
            res["band_hi_90"] = np.where(np.isfinite(preds), preds * np.exp(q_vec), np.nan)
        for k, v in factors.items():
            res[k] = v
        return res

    def predict_quotes(
        self, loads, clean_history, conformal_q_by_tier, market=None, strict: bool = True
    ):
        """Return baseline predictions, historical guardrails and conditional margin decisions."""
        details = self.predict_with_details(loads, strict=strict, conformal_q_by_tier=conformal_q_by_tier)
        return sales_decisions(loads, clean_history, details, market)

    def predict(
        self,
        df: pd.DataFrame,
        strict: bool = True,
        external_mi_by_date: dict[str, float] | None = None,
        enforce_horizon: bool = True,
    ) -> np.ndarray:
        """Predict dollar rates. Raises ValueError on contract-violating rows when strict=True.

        Dates beyond the validated horizon violate the contract unless `enforce_horizon=False`.
        """
        details = self.predict_with_details(
            df, strict=strict, external_mi_by_date=external_mi_by_date, enforce_horizon=enforce_horizon
        )
        return details["predicted_rate"].to_numpy(dtype=float)
