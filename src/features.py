from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer


def haversine_miles(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Compute great-circle distance in miles between coordinate arrays."""
    radius_miles = 3958.8
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * radius_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


class MarketIndexForecaster:
    """Forecasts daily macro market_index from calendar date alone.

    Used as a leak-free fallback when inference inputs omit market_index
    (e.g., standalone scenario tables like december_chart_inputs.csv or
    single-load online scoring with missing market_index).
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
    """End-to-end data cleaning and feature engineering pipeline.

    Addresses key data quality issues discovered during EDA:
    1. Drops unstable `quote_signal` (flips correlation sign across months in
       train and degrades to pure N(2.05, 0.22^2) noise in Nov-Dec validation).
    2. Repairs sign-flipped negative `weight` values via abs(weight) and imputes
       missing weights using training median while preserving missing/cap flags.
    3. Imputes missing `market_index` using same-date batch mean when available
       (within-day std is 0.025 vs overall std 0.168), falling back to
       MarketIndexForecaster for standalone rows without batch peers.
    4. Backfills missing city coordinates from the training city registry.
    5. Builds geodesic, directional corridor, S-curve payload, and equipment-
       interacted End-of-Quarter (EOQ) seasonal features.
    """

    def __init__(
        self,
        fix_weight: bool = True,
        drop_quote_signal: bool = True,
        use_eoq_and_trend: bool = True,
    ) -> None:
        self.fix_weight = fix_weight
        self.drop_quote_signal = drop_quote_signal
        self.use_eoq_and_trend = use_eoq_and_trend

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

        w = pd.to_numeric(df["weight"], errors="coerce")
        if self.fix_weight:
            w = w.abs()
        self.weight_median_ = float(w.median())

        self.mi_forecaster_ = MarketIndexForecaster().fit(df)

        log_dist = np.log(np.clip(pd.to_numeric(df["distance"], errors="coerce").values, 1.0, None))
        self.dist_spline_ = SplineTransformer(
            n_knots=7, degree=3, include_bias=False, extrapolation="linear"
        ).fit(log_dist.reshape(-1, 1))
        return self

    def transform_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["dt"] = pd.to_datetime(out["date"])

        # Backfill coordinates if absent (e.g., december_chart_inputs.csv)
        if "pickup_lat" not in out.columns:
            out["pickup_lat"] = out["pickup"].map(self.city_lat_)
            out["pickup_lon"] = out["pickup"].map(self.city_lon_)
        else:
            out["pickup_lat"] = out["pickup_lat"].fillna(out["pickup"].map(self.city_lat_))
            out["pickup_lon"] = out["pickup_lon"].fillna(out["pickup"].map(self.city_lon_))

        if "delivery_lat" not in out.columns:
            out["delivery_lat"] = out["delivery"].map(self.city_lat_)
            out["delivery_lon"] = out["delivery"].map(self.city_lon_)
        else:
            out["delivery_lat"] = out["delivery_lat"].fillna(out["delivery"].map(self.city_lat_))
            out["delivery_lon"] = out["delivery_lon"].fillna(out["delivery"].map(self.city_lon_))

        # Clean weight
        w_raw = pd.to_numeric(out["weight"], errors="coerce")
        out["w_missing"] = w_raw.isna().astype(float)
        out["w_was_negative"] = (w_raw < 0).astype(float)
        w = w_raw.abs() if self.fix_weight else w_raw
        out["w_clean"] = w.fillna(self.weight_median_)
        out["w_is_cap"] = (out["w_clean"] >= 47500.0).astype(float)

        # Clean & aggregate market_index
        mi_forecast = self.mi_forecaster_.predict(out["dt"])
        if "market_index" in out.columns:
            mi_raw = pd.to_numeric(out["market_index"], errors="coerce")
            out["mi_missing"] = mi_raw.isna().astype(float)
            day_cnt = mi_raw.groupby(out["dt"]).transform("count")
            day_mean = mi_raw.groupby(out["dt"]).transform("mean")
            mi_daily = np.where(day_cnt >= 5, day_mean, mi_forecast)
            mi_clean = np.where(mi_raw.notna(), mi_raw, mi_daily)
        else:
            out["mi_missing"] = 1.0
            mi_daily = mi_forecast
            mi_clean = mi_forecast

        out["mi_daily"] = mi_daily
        out["mi_clean"] = mi_clean
        out["mi_dev"] = out["mi_clean"] - out["mi_daily"]

        # Spatial & directional corridor geometry
        out["distance"] = pd.to_numeric(out["distance"], errors="coerce").astype(float)
        out["hav"] = haversine_miles(
            out["pickup_lat"].values,
            out["pickup_lon"].values,
            out["delivery_lat"].values,
            out["delivery_lon"].values,
        )
        out["hav_safe"] = np.maximum(out["hav"], 1.0)
        out["circuity"] = out["distance"] / out["hav_safe"]
        out["dlat"] = out["delivery_lat"] - out["pickup_lat"]
        out["dlon"] = (out["delivery_lon"] - out["pickup_lon"]) * 0.81
        out["mid_lat"] = 0.5 * (out["pickup_lat"] + out["delivery_lat"])
        out["mid_lon"] = 0.5 * (out["pickup_lon"] + out["delivery_lon"])
        bearing = np.arctan2(out["dlat"].values, out["dlon"].values)
        out["sin_bearing"] = np.sin(bearing)
        out["cos_bearing"] = np.cos(bearing)

        # Calendar & End-of-Quarter (EOQ) shipping surge features
        out["doy"] = out["dt"].dt.dayofyear.astype(float)
        out["dow"] = out["dt"].dt.dayofweek.astype(int)
        out["month"] = out["dt"].dt.month.astype(int)
        out["dom"] = out["dt"].dt.day.astype(float)
        out["dim"] = out["dt"].dt.days_in_month.astype(float)
        out["month_prog"] = (out["dom"] - 1.0) / np.maximum(out["dim"] - 1.0, 1.0)
        out["is_eoq_month"] = out["month"].isin([3, 6, 9, 12]).astype(float)
        out["eoq_ramp"] = out["is_eoq_month"] * out["month_prog"]

        # Equipment indicators
        out["is_flatbed"] = (out["equipment"] == "Flatbed").astype(float)
        out["is_reefer"] = (out["equipment"] == "Reefer").astype(float)
        return out

    def build_structural_matrix(self, proc: pd.DataFrame) -> np.ndarray:
        d = proc["distance"].values
        log_d = np.log(np.clip(d, 1.0, None))
        d_splines = self.dist_spline_.transform(log_d.reshape(-1, 1))
        w = proc["w_clean"].values
        flat = proc["is_flatbed"].values
        reef = proc["is_reefer"].values

        cols = [
            d_splines,
            (1.0 / d)[:, None],
            np.sqrt(d)[:, None],
            proc["hav"].values[:, None],
            np.log(proc["hav_safe"].values)[:, None],
            (w / 10000.0)[:, None],
            ((w / 10000.0) ** 2)[:, None],
            np.tanh((w - 30500.0) / 7000.0)[:, None],
            np.tanh((w - 25500.0) / 4500.0)[:, None],
            np.tanh((w - 35500.0) / 4500.0)[:, None],
            proc["w_is_cap"].values[:, None],
            proc["w_missing"].values[:, None],
            proc["mi_clean"].values[:, None],
            proc["mi_daily"].values[:, None],
            flat[:, None],
            reef[:, None],
            (flat * log_d)[:, None],
            (reef * log_d)[:, None],
            proc["dlat"].values[:, None],
            proc["dlon"].values[:, None],
        ]
        for k in range(1, 7):
            cols.append((proc["dow"].values == k).astype(float)[:, None])

        if self.use_eoq_and_trend:
            doy = proc["doy"].values
            s1 = np.sin(2.0 * np.pi * doy / 365.25)
            c1 = np.cos(2.0 * np.pi * doy / 365.25)
            eoq = proc["eoq_ramp"].values
            cols.extend(
                [
                    (doy / 365.0)[:, None],
                    s1[:, None],
                    c1[:, None],
                    proc["month_prog"].values[:, None],
                    eoq[:, None],
                    (eoq * flat)[:, None],
                    (eoq * reef)[:, None],
                    (proc["is_eoq_month"].values * flat)[:, None],
                    (proc["is_eoq_month"].values * reef)[:, None],
                ]
            )
        else:
            cols.append(proc["month"].values.astype(float)[:, None])

        if not self.drop_quote_signal and "quote_signal" in proc.columns:
            cols.append(proc["quote_signal"].values[:, None])

        return np.hstack(cols)
