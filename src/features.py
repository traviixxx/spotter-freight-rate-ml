from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src.contracts import VALIDATED_HORIZON_DAYS, InputGateResult, validate_serving_inputs

EPOCH = pd.Timestamp("2025-01-01")


class MarketIndexForecaster:
    """Point-in-time calendar forecaster for macro market_index.

    Fit strictly on historical training dates before the cutoff. Serves as an
    idempotent fallback when an inference row omits market_index (e.g.,
    december_chart_inputs.csv or single-load online requests with missing MI).
    """

    def _basis(self, doy: np.ndarray, dow: np.ndarray) -> np.ndarray:
        cols = [
            np.ones(len(doy)),
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
            np.sin(4.0 * np.pi * doy / 365.25),
            np.cos(4.0 * np.pi * doy / 365.25),
        ]
        for k in range(1, 7):
            cols.append((dow == k).astype(float))
        return np.column_stack(cols)

    def fit(self, df: pd.DataFrame) -> MarketIndexForecaster:
        valid = df.dropna(subset=["market_index"]).copy()
        dt = pd.to_datetime(valid["date"])
        daily = valid.groupby(dt)["market_index"].mean()
        self.train_max_date_ = pd.Timestamp(daily.index.max())
        doy = daily.index.dayofyear.values.astype(float)
        dow = daily.index.dayofweek.values
        X = self._basis(doy, dow)
        self.coef_, _, _, _ = np.linalg.lstsq(X, daily.values, rcond=None)
        return self

    def predict(self, dt_series: pd.Series) -> np.ndarray:
        dt = pd.to_datetime(dt_series)
        doy = dt.dt.dayofyear.values.astype(float)
        dow = dt.dt.dayofweek.values
        return self._basis(doy, dow) @ self.coef_


class FreightFeatureProcessor:
    """Idempotent, collinearity-checked feature processor for freight rates.

    Key design properties (per forecast-skills):
    - Drops target-leakage column `quote_signal` (|r| = 0.997 on core rows).
    - Continuous secular trend `(date - 2025-01-01) / 365.25` (zero year-end cliff).
    - Excludes collinear `haversine` / `log(haversine)` from linear terms
      (prevents -24% extrapolation blowup on short-coord pairs like NY->Allentown).
    - Errors-in-Variables (EIV) train-only denoising: during `fit` (is_train=True),
      uses historical daily mean `market_index` to obtain unbiased coefficients;
      during serving (is_train=False), uses ONLY the row's own `market_index`
      (or optional point-in-time snapshot / calendar fallback), guaranteeing
      100% single-row idempotency (`batch == single_row` to 1e-12).
    - Standardizes all continuous columns before Ridge L2 regularization.
    """

    def __init__(
        self,
        use_harmonics: bool = True,
        use_eoq: bool = True,
        use_eiv_train_denoise: bool = True,
    ) -> None:
        self.use_harmonics = use_harmonics
        self.use_eoq = use_eoq
        self.use_eiv_train_denoise = use_eiv_train_denoise

    def fit(self, df: pd.DataFrame) -> FreightFeatureProcessor:
        p_coords = (
            df[["pickup", "pickup_lat", "pickup_lon"]]
            .drop_duplicates("pickup")
            .set_index("pickup")
        )
        d_coords = (
            df[["delivery", "delivery_lat", "delivery_lon"]]
            .drop_duplicates("delivery")
            .set_index("delivery")
        )
        self.city_lat_ = p_coords["pickup_lat"].combine_first(d_coords["delivery_lat"]).to_dict()
        self.city_lon_ = p_coords["pickup_lon"].combine_first(d_coords["delivery_lon"]).to_dict()
        self.seen_cities_ = set(self.city_lat_.keys())

        gate = validate_serving_inputs(df, self.city_lat_, self.city_lon_, strict=False)
        valid = gate.frame.loc[gate.valid_mask].copy()

        self.weight_median_ = float(valid["_w_abs"].median())
        self.mi_forecaster_ = MarketIndexForecaster().fit(valid)
        self.train_min_date_ = pd.Timestamp(valid["_dt"].min())
        self.train_max_date_ = pd.Timestamp(valid["_dt"].max())

        log_d = np.log(valid["distance"].to_numpy(dtype=float))
        self.dist_spline_ = SplineTransformer(
            n_knots=6, degree=3, include_bias=False, extrapolation="linear"
        ).fit(log_d.reshape(-1, 1))

        # Fit StandardScaler on continuous structural matrix using training rows
        proc = self._enrich_valid_frame(valid, is_train=True)
        cont, _, self.group_slices_, self.feature_names_ = self._raw_structural_blocks(proc)
        self.scaler_ = StandardScaler().fit(cont)
        return self

    def gate_inputs(
        self, df: pd.DataFrame, strict: bool = False, enforce_horizon: bool = True
    ) -> InputGateResult:
        """Apply the serving contract. `enforce_horizon=False` is for backtests and diagnostics only."""
        valid_after = self.train_max_date_ if enforce_horizon else None
        valid_until = (
            self.train_max_date_ + pd.DateOffset(days=VALIDATED_HORIZON_DAYS) if enforce_horizon else None
        )
        return validate_serving_inputs(
            df,
            self.city_lat_,
            self.city_lon_,
            strict=strict,
            valid_until=valid_until,
            valid_after=valid_after,
        )

    def _enrich_valid_frame(
        self,
        gated_valid: pd.DataFrame,
        is_train: bool,
        external_mi_by_date: dict[str, float] | None = None,
    ) -> pd.DataFrame:
        out = gated_valid.copy()
        out["dt"] = out["_dt"]
        out["w_clean"] = out["_w_abs"].fillna(self.weight_median_)
        out["w_missing"] = out["_w_missing"]
        out["w_cap"] = (out["w_clean"] >= 47_500.0).astype(float)

        mi_raw = out["_mi_raw"]
        mi_fallback = self.mi_forecaster_.predict(out["dt"])
        if external_mi_by_date is not None and not is_train:
            snap = out["dt"].dt.strftime("%Y-%m-%d").map(external_mi_by_date).to_numpy(dtype=float)
            mi_fallback = np.where(np.isfinite(snap), snap, mi_fallback)

        if is_train and self.use_eiv_train_denoise:
            # EIV denoising strictly on historical training days -> eliminates attenuation bias
            day_mean = mi_raw.groupby(out["dt"]).transform("mean").to_numpy(dtype=float)
            out["mi_feat"] = np.where(np.isfinite(day_mean), day_mean, mi_fallback)
        else:
            # 100% single-row idempotent serving: never peeks at peer rows in the batch
            raw_arr = mi_raw.to_numpy(dtype=float)
            out["mi_feat"] = np.where(np.isfinite(raw_arr), raw_arr, mi_fallback)

        out["mi_missing"] = out["_mi_missing"]

        # Continuous secular trend (no year-boundary reset) + periodic calendar terms
        out["trend_yr"] = (out["dt"] - EPOCH).dt.days.astype(float) / 365.25
        out["doy"] = out["dt"].dt.dayofyear.astype(float)
        out["dow"] = out["dt"].dt.dayofweek.astype(int)
        out["dom"] = out["dt"].dt.day.astype(float)
        out["dim"] = out["dt"].dt.days_in_month.astype(float)
        out["month_prog"] = (out["dom"] - 1.0) / np.maximum(out["dim"] - 1.0, 1.0)
        out["is_eoq"] = out["dt"].dt.month.isin([3, 6, 9, 12]).astype(float)
        out["eoq_ramp"] = out["is_eoq"] * out["month_prog"]

        out["is_flatbed"] = (out["equipment"] == "Flatbed").astype(float)
        out["is_reefer"] = (out["equipment"] == "Reefer").astype(float)

        out["dlat"] = out["delivery_lat"] - out["pickup_lat"]
        out["dlon"] = (out["delivery_lon"] - out["pickup_lon"]) * 0.81

        # Confidence tier for downstream conformal intervals
        unseen = (~out["pickup"].isin(self.seen_cities_)) | (~out["delivery"].isin(self.seen_cities_))
        missing_key = (out["w_missing"] > 0.5) | (out["mi_missing"] > 0.5)
        out["confidence_tier"] = np.where(
            unseen,
            "unseen_city",
            np.where(missing_key, "missing_feature", "standard"),
        )
        return out

    def _raw_structural_blocks(
        self, proc: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, dict[str, slice], list[str]]:
        d = proc["distance"].to_numpy(dtype=float)
        log_d = np.log(d)
        d_sp = self.dist_spline_.transform(log_d.reshape(-1, 1))
        w = proc["w_clean"].to_numpy(dtype=float)
        flat = proc["is_flatbed"].to_numpy(dtype=float)
        reef = proc["is_reefer"].to_numpy(dtype=float)
        doy = proc["doy"].to_numpy(dtype=float)
        eoq = proc["eoq_ramp"].to_numpy(dtype=float)

        cont_blocks: list[tuple[str, np.ndarray, list[str]]] = [
            (
                "distance",
                np.hstack([d_sp, (1.0 / d)[:, None]]),
                [f"log_dist_sp{i}" for i in range(d_sp.shape[1])] + ["inv_dist"],
            ),
            (
                "weight",
                np.column_stack(
                    [
                        w / 10_000.0,
                        np.tanh((w - 30_500.0) / 7_000.0),
                        np.tanh((w - 25_500.0) / 4_500.0),
                        np.tanh((w - 35_500.0) / 4_500.0),
                    ]
                ),
                ["w_10k", "w_tanh_mid", "w_tanh_lo", "w_tanh_hi"],
            ),
            ("market_index", proc["mi_feat"].to_numpy(dtype=float)[:, None], ["market_index"]),
            ("direction", np.column_stack([proc["dlat"].to_numpy(dtype=float), proc["dlon"].to_numpy(dtype=float)]), ["dlat", "dlon"]),
        ]

        cal_cols = [proc["trend_yr"].to_numpy(dtype=float)]
        cal_names = ["trend_yr"]
        if self.use_harmonics:
            cal_cols.extend(
                [
                    np.sin(2.0 * np.pi * doy / 365.25),
                    np.cos(2.0 * np.pi * doy / 365.25),
                ]
            )
            cal_names.extend(["sin_1yr", "cos_1yr"])
        cal_cols.append(proc["month_prog"].to_numpy(dtype=float))
        cal_names.append("month_prog")
        if self.use_eoq:
            cal_cols.extend([eoq, eoq * flat, eoq * reef])
            cal_names.extend(["eoq_ramp", "eoq_x_flat", "eoq_x_reef"])
        cont_blocks.append(("calendar_cont", np.column_stack(cal_cols), cal_names))

        flag_blocks: list[tuple[str, np.ndarray, list[str]]] = [
            (
                "weight_flags",
                np.column_stack([proc["w_cap"].to_numpy(dtype=float), proc["w_missing"].to_numpy(dtype=float)]),
                ["w_cap", "w_missing"],
            ),
            ("mi_flags", proc["mi_missing"].to_numpy(dtype=float)[:, None], ["mi_missing"]),
            ("equipment", np.column_stack([flat, reef]), ["is_flatbed", "is_reefer"]),
            (
                "calendar_flags",
                np.column_stack(
                    (
                        [proc["is_eoq"].to_numpy(dtype=float) * flat, proc["is_eoq"].to_numpy(dtype=float) * reef]
                        if self.use_eoq
                        else []
                    )
                    + [(proc["dow"].to_numpy() == k).astype(float) for k in range(1, 7)]
                ),
                (["is_eoq_flat", "is_eoq_reef"] if self.use_eoq else []) + [f"dow_{k}" for k in range(1, 7)],
            ),
        ]

        cont_arrays, flag_arrays = [], []
        slices: dict[str, slice] = {}
        names: list[str] = []
        cursor = 0
        for grp, arr, col_names in cont_blocks:
            cont_arrays.append(arr)
            slices[grp] = slice(cursor, cursor + arr.shape[1])
            names.extend(col_names)
            cursor += arr.shape[1]
        for grp, arr, col_names in flag_blocks:
            flag_arrays.append(arr)
            slices[grp] = slice(cursor, cursor + arr.shape[1])
            names.extend(col_names)
            cursor += arr.shape[1]

        return np.hstack(cont_arrays), np.hstack(flag_arrays), slices, names

    def build_structural_matrix(self, proc: pd.DataFrame) -> np.ndarray:
        cont, flags, _, _ = self._raw_structural_blocks(proc)
        return np.hstack([self.scaler_.transform(cont), flags])

    def transform_valid(
        self,
        gated_valid: pd.DataFrame,
        is_train: bool = False,
        external_mi_by_date: dict[str, float] | None = None,
    ) -> tuple[pd.DataFrame, np.ndarray]:
        proc = self._enrich_valid_frame(
            gated_valid, is_train=is_train, external_mi_by_date=external_mi_by_date
        )
        X_struct = self.build_structural_matrix(proc)
        return proc, X_struct
