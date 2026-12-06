from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

SCHEMA_VERSION = "2.0.0"
GATE_VERSION = "2.0.0"

ALLOWED_EQUIPMENT = ("Dry Van", "Flatbed", "Reefer")
DISTANCE_BOUNDS = (1.0, 5_000.0)
WEIGHT_BOUNDS = (1_000.0, 80_000.0)
MARKET_INDEX_BOUNDS = (0.4, 2.5)
LAT_BOUNDS = (20.0, 55.0)
LON_BOUNDS = (-135.0, -60.0)
CIRCUITY_WARN_BOUNDS = (1.0, 2.0)
# Days after the last training date for which forecasts were validated (two-month folds).
VALIDATED_HORIZON_DAYS = 61

# Training label filter constants (centralized in one place)
LABEL_MAD_THRESHOLD = 6.0
LEGACY_RPM_BOUNDS = (1.30, 3.80)


def haversine_miles(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Great-circle distance in miles between coordinate arrays."""
    radius_miles = 3958.8
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * radius_miles * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@dataclass
class InputGateResult:
    frame: pd.DataFrame
    valid_mask: np.ndarray
    reject_reasons: list[list[str]]
    warning_flags: list[list[str]]
    rule_counts: dict[str, int]
    schema_version: str = SCHEMA_VERSION
    gate_version: str = GATE_VERSION


def validate_serving_inputs(
    df: pd.DataFrame,
    city_lat: dict[str, float] | None = None,
    city_lon: dict[str, float] | None = None,
    strict: bool = False,
    valid_until: pd.Timestamp | None = None,
    valid_after: pd.Timestamp | None = None,
) -> InputGateResult:
    """Serving-time input contract (strictly independent of target labels).

    Enforces closed categories, positive distance, valid US coordinates,
    plausible weight / market_index ranges, named pickup / delivery, and parseable dates.
    When `valid_after` / `valid_until` are given, rows dated on/before the training cutoff
    or beyond the validated forward horizon are rejected.
    - Hard violations -> row rejected (raises ValueError if strict=True, else
      marked invalid so bad rows return NaN without crashing a batch).
    - Auto-repaired / degraded fields -> accepted with explicit per-row flags.
    """
    required_cols = {"pickup", "delivery", "distance", "equipment", "weight", "date"}
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"INPUT_SCHEMA_MISSING_COLUMNS: {missing_cols}")

    out = df.copy().reset_index(drop=True)
    n = len(out)
    reject_reasons: list[list[str]] = [[] for _ in range(n)]
    warning_flags: list[list[str]] = [[] for _ in range(n)]
    rule_counts: dict[str, int] = {}

    def _add(mask: np.ndarray, code: str, is_reject: bool) -> None:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return
        rule_counts[code] = rule_counts.get(code, 0) + int(len(idx))
        target = reject_reasons if is_reject else warning_flags
        for i in idx:
            target[int(i)].append(code)

    # 1. Date
    dt = pd.to_datetime(out["date"], errors="coerce")
    out["_dt"] = dt
    _add(dt.isna().to_numpy(), "INPUT_DATE_INVALID", is_reject=True)
    if valid_after is not None:
        _add((dt <= valid_after).to_numpy(), "INPUT_DATE_BEFORE_HORIZON", is_reject=True)
    if valid_until is not None:
        _add((dt > valid_until).to_numpy(), "INPUT_DATE_BEYOND_HORIZON", is_reject=True)

    # 1b. Pickup / delivery names (lane effects are keyed on them; coordinates alone are not a lane)
    for prefix in ("pickup", "delivery"):
        blank = out[prefix].isna() | (out[prefix].astype(str).str.strip() == "")
        _add(blank.to_numpy(), "INPUT_LOCATION_MISSING", is_reject=True)

    # 2. Equipment closed vocabulary
    eq = out["equipment"].astype(str)
    bad_eq = out["equipment"].isna().to_numpy() | (~eq.isin(ALLOWED_EQUIPMENT)).to_numpy()
    _add(bad_eq, "INPUT_EQUIPMENT_INVALID", is_reject=True)

    # 3. Distance
    dist = pd.to_numeric(out["distance"], errors="coerce")
    out["distance"] = dist
    bad_dist = (
        dist.isna().to_numpy()
        | (~np.isfinite(dist.fillna(0.0).to_numpy()))
        | (dist.to_numpy() < DISTANCE_BOUNDS[0])
        | (dist.to_numpy() > DISTANCE_BOUNDS[1])
    )
    _add(bad_dist, "INPUT_DISTANCE_INVALID", is_reject=True)

    # 4. Coordinates (backfill from city registry when columns absent/missing)
    for prefix in ("pickup", "delivery"):
        lat_col, lon_col = f"{prefix}_lat", f"{prefix}_lon"
        if lat_col not in out.columns:
            out[lat_col] = out[prefix].map(city_lat) if city_lat else np.nan
        elif city_lat:
            out[lat_col] = pd.to_numeric(out[lat_col], errors="coerce").fillna(out[prefix].map(city_lat))
        else:
            out[lat_col] = pd.to_numeric(out[lat_col], errors="coerce")

        if lon_col not in out.columns:
            out[lon_col] = out[prefix].map(city_lon) if city_lon else np.nan
        elif city_lon:
            out[lon_col] = pd.to_numeric(out[lon_col], errors="coerce").fillna(out[prefix].map(city_lon))
        else:
            out[lon_col] = pd.to_numeric(out[lon_col], errors="coerce")

    plat = out["pickup_lat"].to_numpy(dtype=float)
    plon = out["pickup_lon"].to_numpy(dtype=float)
    dlat = out["delivery_lat"].to_numpy(dtype=float)
    dlon = out["delivery_lon"].to_numpy(dtype=float)
    bad_coords = (
        (~np.isfinite(plat))
        | (~np.isfinite(plon))
        | (~np.isfinite(dlat))
        | (~np.isfinite(dlon))
        | (plat < LAT_BOUNDS[0])
        | (plat > LAT_BOUNDS[1])
        | (dlat < LAT_BOUNDS[0])
        | (dlat > LAT_BOUNDS[1])
        | (plon < LON_BOUNDS[0])
        | (plon > LON_BOUNDS[1])
        | (dlon < LON_BOUNDS[0])
        | (dlon > LON_BOUNDS[1])
        | ((plat == 0.0) & (plon == 0.0))
        | ((dlat == 0.0) & (dlon == 0.0))
    )
    _add(bad_coords, "INPUT_COORDS_INVALID", is_reject=True)

    # 5. Weight (sign-flip repair + missing flag + unit-error reject)
    w_raw = pd.to_numeric(out["weight"], errors="coerce")
    w_missing = w_raw.isna().to_numpy()
    w_neg = (~w_missing) & (w_raw.to_numpy() < 0)
    w_abs = w_raw.abs()
    bad_weight = (~w_missing) & (
        (~np.isfinite(w_abs.fillna(0.0).to_numpy()))
        | (w_abs.to_numpy() < WEIGHT_BOUNDS[0])
        | (w_abs.to_numpy() > WEIGHT_BOUNDS[1])
    )
    _add(w_missing, "INPUT_WEIGHT_MISSING", is_reject=False)
    _add(w_neg, "INPUT_WEIGHT_SIGN_FLIPPED", is_reject=False)
    _add(bad_weight, "INPUT_WEIGHT_OUT_OF_RANGE", is_reject=True)
    out["_w_abs"] = w_abs
    out["_w_missing"] = w_missing.astype(float)
    out["_w_neg"] = w_neg.astype(float)

    # 6. Market index (missing flag + unit-error reject)
    if "market_index" in out.columns:
        mi_raw = pd.to_numeric(out["market_index"], errors="coerce")
    else:
        mi_raw = pd.Series(np.nan, index=out.index, dtype=float)
    mi_missing = mi_raw.isna().to_numpy()
    bad_mi = (~mi_missing) & (
        (~np.isfinite(mi_raw.fillna(1.0).to_numpy()))
        | (mi_raw.to_numpy() < MARKET_INDEX_BOUNDS[0])
        | (mi_raw.to_numpy() > MARKET_INDEX_BOUNDS[1])
    )
    _add(mi_missing, "INPUT_MARKET_INDEX_MISSING", is_reject=False)
    _add(bad_mi, "INPUT_MARKET_INDEX_OUT_OF_RANGE", is_reject=True)
    out["_mi_raw"] = mi_raw
    out["_mi_missing"] = mi_missing.astype(float)

    # 7. Geometry circuity audit flag (non-blocking; log(hav) is excluded from model)
    hav = np.where(~bad_coords, haversine_miles(plat, plon, dlat, dlon), np.nan)
    circ = np.where((~bad_coords) & (~bad_dist) & (hav > 0.0), dist.to_numpy() / np.maximum(hav, 1e-6), np.nan)
    bad_circ = np.isfinite(circ) & ((circ < CIRCUITY_WARN_BOUNDS[0]) | (circ > CIRCUITY_WARN_BOUNDS[1]))
    _add(bad_circ, "INPUT_GEOMETRY_CIRCUITY_ANOMALY", is_reject=False)
    out["_hav"] = hav

    valid_mask = np.array([len(r) == 0 for r in reject_reasons], dtype=bool)

    if strict and not valid_mask.all():
        bad_idx = np.where(~valid_mask)[0]
        first = int(bad_idx[0])
        raise ValueError(
            f"Serving input contract rejected {len(bad_idx)}/{n} row(s); "
            f"first row={first} reasons={reject_reasons[first]}"
        )

    return InputGateResult(
        frame=out,
        valid_mask=valid_mask,
        reject_reasons=reject_reasons,
        warning_flags=warning_flags,
        rule_counts=rule_counts,
    )


@dataclass
class LabelGateResult:
    clean_frame: pd.DataFrame
    quarantine: pd.DataFrame
    summary: dict[str, Any]


def filter_training_labels(df: pd.DataFrame, target_col: str = "posted_rate") -> LabelGateResult:
    """Training-only label hygiene gate with quarantine table & shadow comparison.

    Primary rule (LABEL_RESIDUAL_OUTLIER): |log residual| > 6.0 MAD relative to a
    simple robust log-distance + equipment baseline (adapts cleanly to market
    inflation unlike fixed absolute RPM ceilings).
    Also audits agreement against the legacy absolute RPM bounds (1.30, 3.80).
    """
    if target_col not in df.columns:
        raise ValueError(f"LABEL_COLUMN_MISSING: {target_col}")

    work = df.copy().reset_index(drop=True)
    y = pd.to_numeric(work[target_col], errors="coerce").to_numpy(dtype=float)
    d = pd.to_numeric(work["distance"], errors="coerce").to_numpy(dtype=float)

    invalid_y = (~np.isfinite(y)) | (y <= 0.0) | (~np.isfinite(d)) | (d <= 0.0)
    rpm = np.where(~invalid_y, y / d, np.nan)

    # Fit simple robust baseline on central 2%..98% RPM core (avoids masking by 4x/0.25x errors)
    finite_rpm = rpm[~invalid_y]
    q02, q98 = np.quantile(finite_rpm, [0.02, 0.98])
    core_mask = (~invalid_y) & (rpm >= q02) & (rpm <= q98)

    X_base = np.column_stack(
        [
            np.log(np.where(~invalid_y, d, 1.0)),
            1.0 / np.where(~invalid_y, d, 1.0),
            (work["equipment"] == "Flatbed").astype(float).to_numpy(),
            (work["equipment"] == "Reefer").astype(float).to_numpy(),
        ]
    )
    y_log = np.where(~invalid_y, np.log(np.maximum(y, 1e-6)), np.nan)
    base_reg = Ridge(alpha=1.0).fit(X_base[core_mask], y_log[core_mask])
    log_res = np.where(~invalid_y, y_log - base_reg.predict(X_base), np.nan)

    res_core = log_res[core_mask]
    med = float(np.median(res_core))
    mad_sigma = float(np.median(np.abs(res_core - med)) * 1.4826)
    mad_z = np.where(~invalid_y, np.abs(log_res - med) / max(mad_sigma, 1e-6), np.inf)

    rel_suspect = (~invalid_y) & (mad_z > LABEL_MAD_THRESHOLD)
    abs_suspect = (~invalid_y) & ((rpm <= LEGACY_RPM_BOUNDS[0]) | (rpm >= LEGACY_RPM_BOUNDS[1]))
    drop_mask = invalid_y | rel_suspect

    # Build quarantine table
    q_idx = np.where(drop_mask)[0]
    rule_codes = [
        "LABEL_NON_POSITIVE" if invalid_y[i] else "LABEL_RESIDUAL_OUTLIER"
        for i in q_idx
    ]
    quarantine = pd.DataFrame(
        {
            "load_id": work.loc[q_idx, "load_id"].values if "load_id" in work.columns else q_idx,
            "date": work.loc[q_idx, "date"].values if "date" in work.columns else "",
            "rule_code": rule_codes,
            "posted_rate": y[q_idx],
            "distance": d[q_idx],
            "rpm": np.round(rpm[q_idx], 4),
            "residual_mad_z": np.round(mad_z[q_idx], 2),
            "legacy_abs_flag": abs_suspect[q_idx],
        }
    )

    clean_frame = work.loc[~drop_mask].copy().reset_index(drop=True)
    summary = {
        "gate_version": GATE_VERSION,
        "n_total": int(len(work)),
        "n_kept": int(len(clean_frame)),
        "n_quarantined": int(len(quarantine)),
        "quarantine_rate_pct": round(100.0 * len(quarantine) / max(len(work), 1), 3),
        "mad_sigma": round(mad_sigma, 5),
        "mad_threshold": LABEL_MAD_THRESHOLD,
        "shadow_agreement_with_abs_rpm": {
            "both_flagged": int((rel_suspect & abs_suspect).sum()),
            "only_relative_flagged": int((rel_suspect & ~abs_suspect).sum()),
            "only_absolute_flagged": int((~rel_suspect & abs_suspect).sum()),
        },
        "max_kept_rpm": round(float(np.max(rpm[~drop_mask])), 4),
        "min_kept_rpm": round(float(np.min(rpm[~drop_mask])), 4),
    }
    return LabelGateResult(clean_frame=clean_frame, quarantine=quarantine, summary=summary)
