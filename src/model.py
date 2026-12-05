from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import KFold

from src.features import FreightFeatureProcessor


class HybridFreightRateModel:
    """Hybrid Structural + Thin-Plate Spline Spatial + Residual GBDT + Lane-EB Model.

    Designed specifically around the domain mechanics and distribution shifts of
    truckload freight rate forecasting:
    - Extrapolates continuous temporal trends & End-of-Quarter (EOQ) surges into
      future months (Nov-Dec 2025), overcoming tree extrapolation plateaus.
    - Generalizes to unseen cities (12.1% of validation loads) via 2D Thin-Plate
      Spline geostatistical interpolation over city fixed effects.
    - Captures nonlinear 4D origin-destination corridor & equipment interactions
      via an out-of-fold multi-seed HistGradientBoosting residual ensemble.
    - Refines repeat-lane predictions via Empirical Bayes (James-Stein) shrinkage.
    """

    def __init__(
        self,
        clean_outliers: bool = True,
        fix_weight: bool = True,
        drop_quote_signal: bool = True,
        use_spatial_interp: bool = True,
        use_lane_eb: bool = True,
        use_eoq_and_trend: bool = True,
        model_type: str = "hybrid",
        ridge_alpha: float = 1.0,
        tps_smoothing: float = 0.005,
        lane_shrinkage: float = 6.0,
        n_oof_splits: int = 5,
        gbdt_seeds: tuple[int, ...] = (42, 102, 2025),
    ) -> None:
        self.clean_outliers = clean_outliers
        self.fix_weight = fix_weight
        self.drop_quote_signal = drop_quote_signal
        self.use_spatial_interp = use_spatial_interp
        self.use_lane_eb = use_lane_eb
        self.use_eoq_and_trend = use_eoq_and_trend
        self.model_type = model_type
        self.ridge_alpha = ridge_alpha
        self.tps_smoothing = tps_smoothing
        self.lane_shrinkage = lane_shrinkage
        self.n_oof_splits = n_oof_splits
        self.gbdt_seeds = gbdt_seeds

    def _fit_stage1(self, proc: pd.DataFrame, y_log: np.ndarray) -> dict:
        X_struct = self.featurizer_.build_structural_matrix(proc)
        pickups = sorted(proc["pickup"].unique())
        deliveries = sorted(proc["delivery"].unique())
        p_idx = {c: i for i, c in enumerate(pickups)}
        d_idx = {c: i for i, c in enumerate(deliveries)}

        P_mat = np.zeros((len(proc), len(pickups)))
        D_mat = np.zeros((len(proc), len(deliveries)))
        P_mat[np.arange(len(proc)), proc["pickup"].map(p_idx).values] = 1.0
        D_mat[np.arange(len(proc)), proc["delivery"].map(d_idx).values] = 1.0

        X_joint = np.hstack([X_struct, P_mat, D_mat])
        if self.model_type == "huber":
            reg = HuberRegressor(max_iter=1000, alpha=self.ridge_alpha).fit(X_joint, y_log)
        else:
            reg = Ridge(alpha=self.ridge_alpha).fit(X_joint, y_log)

        n_s = X_struct.shape[1]
        n_p = len(pickups)
        struct_coef = reg.coef_[:n_s].copy()
        p_fe = reg.coef_[n_s : n_s + n_p].copy()
        d_fe = reg.coef_[n_s + n_p :].copy()

        p_mean = float(p_fe.mean())
        d_mean = float(d_fe.mean())
        intercept = float(reg.intercept_ + p_mean + d_mean)
        p_fe -= p_mean
        d_fe -= d_mean

        p_coords = (
            proc[["pickup", "pickup_lat", "pickup_lon"]]
            .drop_duplicates("pickup")
            .set_index("pickup")
            .loc[pickups]
        )
        d_coords = (
            proc[["delivery", "delivery_lat", "delivery_lon"]]
            .drop_duplicates("delivery")
            .set_index("delivery")
            .loc[deliveries]
        )
        XY_p = np.column_stack([p_coords["pickup_lat"].values, p_coords["pickup_lon"].values * 0.81])
        XY_d = np.column_stack([d_coords["delivery_lat"].values, d_coords["delivery_lon"].values * 0.81])

        tps_p = RBFInterpolator(XY_p, p_fe, kernel="thin_plate_spline", smoothing=self.tps_smoothing)
        tps_d = RBFInterpolator(XY_d, d_fe, kernel="thin_plate_spline", smoothing=self.tps_smoothing)

        return {
            "intercept": intercept,
            "struct_coef": struct_coef,
            "p_fe_map": dict(zip(pickups, p_fe)),
            "d_fe_map": dict(zip(deliveries, d_fe)),
            "tps_p": tps_p,
            "tps_d": tps_d,
        }

    def _predict_stage1(self, proc: pd.DataFrame, s1: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_struct = self.featurizer_.build_structural_matrix(proc)
        base = s1["intercept"] + X_struct @ s1["struct_coef"]

        XY_p = np.column_stack([proc["pickup_lat"].values, proc["pickup_lon"].values * 0.81])
        XY_d = np.column_stack([proc["delivery_lat"].values, proc["delivery_lon"].values * 0.81])
        tps_p_vals = s1["tps_p"](XY_p) if self.use_spatial_interp else np.zeros(len(proc))
        tps_d_vals = s1["tps_d"](XY_d) if self.use_spatial_interp else np.zeros(len(proc))

        p_seen = np.array([s1["p_fe_map"].get(c, np.nan) for c in proc["pickup"]])
        d_seen = np.array([s1["d_fe_map"].get(c, np.nan) for c in proc["delivery"]])
        p_eff = np.where(np.isnan(p_seen), tps_p_vals, p_seen)
        d_eff = np.where(np.isnan(d_seen), tps_d_vals, d_seen)

        return base + p_eff + d_eff, tps_p_vals, tps_d_vals

    def _build_tree_matrix(
        self,
        proc: pd.DataFrame,
        tps_p_vals: np.ndarray,
        tps_d_vals: np.ndarray,
        stage1_pred: np.ndarray | None = None,
    ) -> np.ndarray:
        cols = [
            proc["distance"].values,
            np.log(np.clip(proc["distance"].values, 1.0, None)),
            proc["hav"].values,
            proc["circuity"].values,
            proc["pickup_lat"].values,
            proc["pickup_lon"].values,
            proc["delivery_lat"].values,
            proc["delivery_lon"].values,
            proc["mid_lat"].values,
            proc["mid_lon"].values,
            proc["dlat"].values,
            proc["dlon"].values,
            proc["sin_bearing"].values,
            proc["cos_bearing"].values,
            proc["w_clean"].values,
            proc["w_missing"].values,
            proc["w_is_cap"].values,
            proc["mi_clean"].values,
            proc["mi_daily"].values,
            proc["mi_dev"].values,
            proc["is_flatbed"].values,
            proc["is_reefer"].values,
            proc["dow"].values.astype(float),
            proc["dom"].values,
            proc["doy"].values,
            proc["month_prog"].values,
            proc["eoq_ramp"].values,
            tps_p_vals,
            tps_d_vals,
        ]
        if stage1_pred is not None:
            cols.append(stage1_pred)
        if not self.drop_quote_signal and "quote_signal" in proc.columns:
            cols.append(proc["quote_signal"].values)
            cols.append(proc["month"].values.astype(float))
        return np.column_stack(cols)

    def _make_gbdt(self, seed: int, residual_mode: bool = True) -> HistGradientBoostingRegressor:
        if residual_mode:
            return HistGradientBoostingRegressor(
                max_iter=320,
                learning_rate=0.035,
                max_leaf_nodes=35,
                min_samples_leaf=40,
                l2_regularization=8.0,
                random_state=seed,
            )
        return HistGradientBoostingRegressor(
            max_iter=450,
            learning_rate=0.04,
            max_leaf_nodes=63,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=seed,
        )

    def fit(self, df: pd.DataFrame) -> HybridFreightRateModel:
        self.featurizer_ = FreightFeatureProcessor(
            fix_weight=self.fix_weight,
            drop_quote_signal=self.drop_quote_signal,
            use_eoq_and_trend=self.use_eoq_and_trend,
        ).fit(df)
        proc = self.featurizer_.transform_dataframe(df)

        # Two-stage target outlier denoising on training data ONLY
        self.n_raw_train_ = len(proc)
        if self.clean_outliers:
            rpm = proc["posted_rate"] / proc["distance"]
            proc = proc[(rpm > 1.30) & (rpm < 3.80)].copy()
            X_tmp = self.featurizer_.build_structural_matrix(proc)
            y_tmp = np.log(proc["posted_rate"].values)
            res_tmp = y_tmp - Ridge(alpha=1.0).fit(X_tmp, y_tmp).predict(X_tmp)
            mad_sigma = float(np.median(np.abs(res_tmp - np.median(res_tmp))) * 1.4826)
            proc = proc[np.abs(res_tmp) <= 4.5 * mad_sigma].copy()
        self.n_clean_train_ = len(proc)
        proc = proc.reset_index(drop=True)

        y_log = np.log(proc["posted_rate"].values)
        self.stage1_ = self._fit_stage1(proc, y_log)
        s1_full, tps_p_full, tps_d_full = self._predict_stage1(proc, self.stage1_)

        if self.model_type in ("ridge", "huber"):
            res1 = y_log - s1_full
            if self.use_lane_eb:
                proc["_res"] = res1
                grp = proc.groupby(["pickup", "delivery"])["_res"].agg(["count", "mean"])
                self.lane_eb_map_ = ((grp["count"] / (grp["count"] + self.lane_shrinkage)) * grp["mean"]).to_dict()
                cnt = proc.set_index(["pickup", "delivery"]).index.map(grp["count"]).values
                sm = proc.set_index(["pickup", "delivery"]).index.map(grp["mean"]).values * cnt
                loo_lane = np.where(cnt > 1, (sm - res1) / (cnt - 1.0 + self.lane_shrinkage), 0.0)
                final_res = y_log - (s1_full + loo_lane)
            else:
                self.lane_eb_map_ = {}
                final_res = res1
            self.smearing_ = float(np.mean(np.exp(final_res)))
            return self

        if self.model_type == "rf":
            X_tr = self._build_tree_matrix(proc, tps_p_full, tps_d_full)
            self.rf_ = RandomForestRegressor(
                n_estimators=160, max_depth=18, min_samples_leaf=10, n_jobs=-1, random_state=42
            ).fit(X_tr, y_log)
            self.smearing_ = 1.0002
            return self

        if self.model_type == "hgb":
            X_tr = self._build_tree_matrix(proc, tps_p_full, tps_d_full)
            self.trees_ = [self._make_gbdt(seed, residual_mode=False).fit(X_tr, y_log) for seed in self.gbdt_seeds]
            pred_tr = np.mean([t.predict(X_tr) for t in self.trees_], axis=0)
            self.smearing_ = float(np.mean(np.exp(y_log - pred_tr)))
            return self

        # Hybrid mode: K-Fold out-of-fold Stage 1 + Stage 2 residual GBDT + Stage 3 Lane EB!
        kf = KFold(n_splits=self.n_oof_splits, shuffle=True, random_state=42)
        oof_s1 = np.zeros(len(proc))
        oof_tps_p = np.zeros(len(proc))
        oof_tps_d = np.zeros(len(proc))
        for tr_idx, va_idx in kf.split(proc):
            s1_fold = self._fit_stage1(proc.iloc[tr_idx], y_log[tr_idx])
            p_va, tp_va, td_va = self._predict_stage1(proc.iloc[va_idx], s1_fold)
            oof_s1[va_idx] = p_va
            oof_tps_p[va_idx] = tp_va
            oof_tps_d[va_idx] = td_va

        res_s1_oof = y_log - oof_s1

        # Compute OOF Stage-2 predictions so Stage-3 Lane EB Shrinkage is properly calibrated!
        oof_s2 = np.zeros(len(proc))
        X_tree_oof = self._build_tree_matrix(proc, oof_tps_p, oof_tps_d, stage1_pred=oof_s1)
        for tr_idx, va_idx in kf.split(proc):
            t_fold = self._make_gbdt(42, residual_mode=True).fit(X_tree_oof[tr_idx], res_s1_oof[tr_idx])
            oof_s2[va_idx] = t_fold.predict(X_tree_oof[va_idx])

        # Fit final multi-seed Stage-2 residual GBDT ensemble on out-of-fold Stage-1 features/residuals
        self.trees_ = [
            self._make_gbdt(seed, residual_mode=True).fit(X_tree_oof, res_s1_oof)
            for seed in self.gbdt_seeds
        ]

        # Stage 3: Empirical Bayes shrinkage on remaining OOF lane residuals
        rem_oof = y_log - (oof_s1 + oof_s2)
        if self.use_lane_eb:
            proc["_rem"] = rem_oof
            grp = proc.groupby(["pickup", "delivery"])["_rem"].agg(["count", "mean"])
            self.lane_eb_map_ = ((grp["count"] / (grp["count"] + self.lane_shrinkage)) * grp["mean"]).to_dict()
            cnt = proc.set_index(["pickup", "delivery"]).index.map(grp["count"]).values
            sm = proc.set_index(["pickup", "delivery"]).index.map(grp["mean"]).values * cnt
            loo_lane = np.where(cnt > 1, (sm - rem_oof) / (cnt - 1.0 + self.lane_shrinkage), 0.0)
            final_oof_res = rem_oof - loo_lane
        else:
            self.lane_eb_map_ = {}
            final_oof_res = rem_oof

        self.smearing_ = float(np.mean(np.exp(final_oof_res)))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        proc = self.featurizer_.transform_dataframe(df)
        s1_pred, tps_p, tps_d = self._predict_stage1(proc, self.stage1_)

        if self.model_type in ("ridge", "huber"):
            lane_adj = (
                np.array([self.lane_eb_map_.get(pair, 0.0) for pair in zip(proc["pickup"], proc["delivery"])])
                if self.use_lane_eb
                else 0.0
            )
            return self.smearing_ * np.exp(s1_pred + lane_adj)

        if self.model_type == "rf":
            X_te = self._build_tree_matrix(proc, tps_p, tps_d)
            return self.smearing_ * np.exp(self.rf_.predict(X_te))

        if self.model_type == "hgb":
            X_te = self._build_tree_matrix(proc, tps_p, tps_d)
            log_pred = np.mean([t.predict(X_te) for t in self.trees_], axis=0)
            return self.smearing_ * np.exp(log_pred)

        X_te = self._build_tree_matrix(proc, tps_p, tps_d, stage1_pred=s1_pred)
        s2_pred = np.mean([t.predict(X_te) for t in self.trees_], axis=0)
        lane_adj = (
            np.array([self.lane_eb_map_.get(pair, 0.0) for pair in zip(proc["pickup"], proc["delivery"])])
            if self.use_lane_eb
            else 0.0
        )
        return self.smearing_ * np.exp(s1_pred + s2_pred + lane_adj)
