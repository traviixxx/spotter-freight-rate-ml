from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


DIST_BUCKET_EDGES = (0.0, 250.0, 500.0, 1000.0, 1750.0, 10_000.0)
DIST_BUCKET_LABELS = ("<=250", "250-500", "500-1000", "1000-1750", ">1750")


def distance_bucket(distance: pd.Series) -> pd.Series:
    return pd.cut(
        pd.to_numeric(distance, errors="coerce"),
        bins=DIST_BUCKET_EDGES,
        labels=DIST_BUCKET_LABELS,
        include_lowest=True,
    ).astype(str)


def conformal_cutoff(abs_scores: np.ndarray, coverage: float = 0.90) -> float:
    """Finite-sample split-conformal quantile ceil((n+1)*coverage)/n."""
    scores = np.sort(np.asarray(abs_scores, dtype=float))
    n = len(scores)
    if n == 0:
        return float("nan")
    rank = min(n, int(np.ceil((n + 1) * coverage)))
    return float(scores[rank - 1])


def assert_disjoint(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    id_col: str = "load_id",
    date_col: str = "date",
    entity_cols: tuple[str, ...] = (),
) -> None:
    """Ensure calibration and test frames share no IDs, dates, or held-out entities."""
    if id_col in cal_df.columns and id_col in test_df.columns:
        overlap_ids = set(cal_df[id_col]).intersection(set(test_df[id_col]))
        if overlap_ids:
            raise AssertionError(f"Conformal calibration/test share {len(overlap_ids)} {id_col} values")
    if date_col in cal_df.columns and date_col in test_df.columns:
        overlap_dates = set(cal_df[date_col]).intersection(set(test_df[date_col]))
        if overlap_dates:
            raise AssertionError(f"Conformal calibration/test share {len(overlap_dates)} dates")
    for col in entity_cols:
        if col in cal_df.columns and col in test_df.columns:
            overlap_ent = set(cal_df[col]).intersection(set(test_df[col]))
            if overlap_ent:
                raise AssertionError(f"Conformal calibration/test share {len(overlap_ent)} entities in {col}")


def calibrate_tiered_conformal(
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_col: str = "posted_rate",
    p_col: str = "predicted_rate",
    tier_col: str = "confidence_tier",
    coverage: float = 0.90,
) -> dict[str, Any]:
    """Calibrate log-multiplicative conformal bands [p*exp(-q), p*exp(q)] per tier on disjoint splits."""
    assert_disjoint(cal_df, test_df, id_col="load_id", date_col="date")

    cal_err = np.abs(np.log(cal_df[p_col].to_numpy(dtype=float) / cal_df[y_col].to_numpy(dtype=float)))
    global_q = conformal_cutoff(cal_err, coverage=coverage)

    tiers_out: dict[str, Any] = {}
    q_by_tier: dict[str, float] = {}
    all_tiers = sorted(set(cal_df[tier_col]).union(set(test_df[tier_col])))

    for t in all_tiers:
        c_mask = (cal_df[tier_col] == t).to_numpy()
        t_mask = (test_df[tier_col] == t).to_numpy()
        n_cal = int(c_mask.sum())
        n_test = int(t_mask.sum())
        q_t = conformal_cutoff(cal_err[c_mask], coverage=coverage) if n_cal >= 25 else global_q
        q_by_tier[str(t)] = round(float(q_t), 5)

        if n_test > 0:
            y_t = test_df.loc[t_mask, y_col].to_numpy(dtype=float)
            p_t = test_df.loc[t_mask, p_col].to_numpy(dtype=float)
            covered = (y_t >= p_t * np.exp(-q_t)) & (y_t <= p_t * np.exp(q_t))
            cov_rate = round(float(np.mean(covered)), 4)
        else:
            cov_rate = None

        tiers_out[str(t)] = {
            "n_cal": n_cal,
            "n_test": n_test,
            "log_q": round(float(q_t), 5),
            "half_width_pct": round(float((np.exp(q_t) - 1.0) * 100.0), 2),
            "test_coverage": cov_rate,
            "auto_approve_eligible": bool(n_test >= 200),
        }

    return {
        "target_coverage": coverage,
        "global_log_q": round(float(global_q), 5),
        "q_by_tier": q_by_tier,
        "tiers": tiers_out,
    }


def critical_ratio(cost_under: float, cost_over: float) -> float:
    return float(cost_under / (cost_under + cost_over))


def quantile_policy_table(
    y_oos: np.ndarray,
    p_oos: np.ndarray,
    quantiles: tuple[float, ...] = (0.50, 0.70, 0.80, 0.90),
) -> list[dict[str, float]]:
    """Convert out-of-sample residuals into newsvendor quote multipliers for Sales/Ops."""
    y = np.asarray(y_oos, dtype=float)
    p = np.asarray(p_oos, dtype=float)
    ratios = y / p
    med_load = float(np.median(y))
    rows = []
    for q in quantiles:
        mult = float(np.quantile(ratios, q))
        quote = p * mult
        under_mask = y > quote
        rows.append(
            {
                "quantile": q,
                "multiplier": round(mult, 4),
                "uplift_pct": round((mult - 1.0) * 100.0, 2),
                "median_load_delta_usd": round(med_load * (mult - 1.0), 2),
                "market_exceeds_quote_pct": round(float(np.mean(under_mask) * 100.0), 2),
                "mean_shortfall_usd": round(float(np.mean(np.maximum(y - quote, 0.0))), 2),
                "mean_overage_usd": round(float(np.mean(np.maximum(quote - y, 0.0))), 2),
            }
        )
    return rows


def _envelope_groups(frame: pd.DataFrame) -> pd.Series:
    return frame["equipment"].astype(str) + "|" + distance_bucket(frame["distance"])


@dataclass
class PriceEnvelope:
    """Historical RPM limits aligned to the loads in one pricing batch."""
    limits: pd.DataFrame
    distance: np.ndarray

    @classmethod
    def for_loads(cls, history: pd.DataFrame, loads: pd.DataFrame) -> PriceEnvelope:
        rates = history["posted_rate"].astype(float) / history["distance"].astype(float)
        limits = rates.groupby(_envelope_groups(history)).agg(["count", "min", "max"])
        aligned = limits.reindex(_envelope_groups(loads)).set_axis(loads.index)
        return cls(aligned, loads["distance"].to_numpy(dtype=float))

    def flags(self, prices: np.ndarray, tol: float = 0.10, min_n: int = 30) -> pd.Series:
        rpm = np.asarray(prices, dtype=float) / self.distance
        limits = self.limits
        flags = np.select(
            [~np.isfinite(rpm), limits["count"].isna(), limits["count"] < min_n,
             rpm < limits["min"] * (1 - tol), rpm > limits["max"] * (1 + tol)],
            ["REJECTED", "UNSEEN_GROUP", "SPARSE_COMPARABLE", "BELOW_ENVELOPE", "ABOVE_ENVELOPE"],
            default="OK",
        )
        return pd.Series(flags, index=limits.index, name="envelope_flag")


def envelope_guardrail(
    history_clean_df: pd.DataFrame,
    new_df: pd.DataFrame,
    new_preds: np.ndarray,
    tol: float = 0.10,
    min_n: int = 30,
) -> tuple[pd.Series, dict[str, int]]:
    """Check one price vector against historical bounds by equipment and distance."""
    flags = PriceEnvelope.for_loads(history_clean_df, new_df).flags(new_preds, tol, min_n)
    return flags, flags.value_counts().to_dict()


def online_level_recalibration(
    dates: pd.Series,
    y: np.ndarray,
    p: np.ndarray,
    window: int = 7,
    lag: int = 1,
) -> np.ndarray:
    """Point-in-time rolling log-residual level recalibration using labels arrived >= lag days ago."""
    dt = pd.to_datetime(dates)
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    log_err = np.log(y_arr / p_arr)
    daily = pd.Series(log_err).groupby(dt).mean().sort_index()
    # Shift by `lag` days so only labels available strictly before prediction day are used
    rolling_adj = daily.shift(lag).rolling(window, min_periods=1).mean().fillna(0.0)
    adj_per_row = dt.map(rolling_adj).fillna(0.0).to_numpy(dtype=float)
    return p_arr * np.exp(adj_per_row)


def shift_sensitivity(
    y: np.ndarray, p: np.ndarray, score_threshold: float = 95.0
) -> dict[str, float]:
    """Find multiplicative bias (%) at which score = 100*(1 - WAPE) drops below threshold."""
    y_arr = np.asarray(y, dtype=float)
    p_arr = np.asarray(p, dtype=float)
    total_y = float(np.sum(np.abs(y_arr)))

    def score_at(mult: float) -> float:
        return 100.0 * (1.0 - float(np.sum(np.abs(y_arr - p_arr * mult))) / total_y)

    # Search upward shift
    hi = 1.0
    while score_at(hi) >= score_threshold and hi < 2.0:
        hi += 0.001
    # Search downward shift
    lo = 1.0
    while score_at(lo) >= score_threshold and lo > 0.5:
        lo -= 0.001

    return {
        "score_threshold": score_threshold,
        "baseline_score": round(score_at(1.0), 3),
        "positive_shift_to_trigger_pct": round((hi - 1.0) * 100.0, 2),
        "negative_shift_to_trigger_pct": round((lo - 1.0) * 100.0, 2),
        "blind_dollar_exposure_up_usd": round(total_y * (hi - 1.0), 0),
        "blind_dollar_exposure_down_usd": round(total_y * (1.0 - lo), 0),
    }


def cusum_daily_bias(
    dates: pd.Series,
    y: np.ndarray,
    p: np.ndarray,
    sigma: float | None = None,
    k: float = 0.5,
    h: float = 4.5,
) -> dict[str, Any]:
    """Two-sided NIST CUSUM on daily mean log error log(p / y)."""
    dt = pd.to_datetime(dates)
    daily = pd.Series(np.log(np.asarray(p, dtype=float) / np.asarray(y, dtype=float))).groupby(dt).mean().sort_index()
    sig = float(daily.std(ddof=1)) if sigma is None else float(sigma)
    sig = max(sig, 1e-6)
    z = daily.to_numpy(dtype=float) / sig

    c_pos, c_neg = 0.0, 0.0
    pos_series, neg_series, alerts = [], [], []
    for d, zi in zip(daily.index, z):
        c_pos = max(0.0, c_pos + zi - k)
        c_neg = max(0.0, c_neg - zi - k)
        pos_series.append(c_pos)
        neg_series.append(c_neg)
        if c_pos > h or c_neg > h:
            alerts.append(pd.Timestamp(d).strftime("%Y-%m-%d"))

    return {
        "n_days": int(len(daily)),
        "daily_sigma": round(sig, 5),
        "k": k,
        "h": h,
        "max_cusum_pos": round(float(max(pos_series) if pos_series else 0.0), 3),
        "max_cusum_neg": round(float(max(neg_series) if neg_series else 0.0), 3),
        "n_alert_days": len(alerts),
        "first_alert_date": alerts[0] if alerts else None,
    }
