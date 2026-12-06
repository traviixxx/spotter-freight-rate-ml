"""Input and label checks for the labeled Spotter pricing replay, unified with src.contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.contracts import (
    ALLOWED_EQUIPMENT,
    DISTANCE_BOUNDS,
    GATE_VERSION,
    LAT_BOUNDS,
    LEGACY_RPM_BOUNDS,
    LON_BOUNDS,
    MARKET_INDEX_BOUNDS,
    SCHEMA_VERSION,
    WEIGHT_BOUNDS,
    filter_training_labels,
)

EQUIPMENT = set(ALLOWED_EQUIPMENT)
IDENTIFIERS = ("load_id", "pickup", "delivery", "equipment")
COORDINATES = ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon")
REQUIRED = {*IDENTIFIERS, *COORDINATES, "date", "distance", "posted_rate"}
OPTIONAL_NUMERIC = ("weight", "market_index")
BLOCKED_FEATURES = ("quote_signal",)


def gate_replay_data(source: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing = REQUIRED - set(source.columns)
    if missing:
        raise ValueError(f"SCHEMA_MISSING_COLUMNS: {', '.join(sorted(missing))}")

    raw_dates = source["date"].astype("string").str.strip()
    rows = source.drop(columns=list(BLOCKED_FEATURES), errors="ignore").copy()
    rows["day"] = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
    rows["date"] = rows.day.dt.strftime("%Y-%m-%d")
    for column in IDENTIFIERS:
        rows[column] = rows[column].astype("string").str.strip()
    for column in (*COORDINATES, "distance", "posted_rate", *OPTIONAL_NUMERIC):
        values = pd.to_numeric(rows.get(column, pd.Series(np.nan, index=rows.index)), errors="coerce")
        rows[column] = values.where(np.isfinite(values))

    missing_identity = rows[list(IDENTIFIERS)].fillna("").eq("").any(axis=1)
    coordinates_valid = (
        rows.pickup_lat.between(*LAT_BOUNDS)
        & rows.delivery_lat.between(*LAT_BOUNDS)
        & rows.pickup_lon.between(*LON_BOUNDS)
        & rows.delivery_lon.between(*LON_BOUNDS)
        & ~((rows.pickup_lat == 0.0) & (rows.pickup_lon == 0.0))
        & ~((rows.delivery_lat == 0.0) & (rows.delivery_lon == 0.0))
    )
    distance_valid = rows.distance.between(*DISTANCE_BOUNDS)
    w_abs = rows.weight.abs()
    weight_out_of_range = rows.weight.notna() & ~w_abs.between(*WEIGHT_BOUNDS)
    mi_out_of_range = rows.market_index.notna() & ~rows.market_index.between(*MARKET_INDEX_BOUNDS)

    input_checks = pd.DataFrame(
        {
            "INPUT_IDENTITY_MISSING": missing_identity,
            "INPUT_LOAD_ID_DUPLICATE": rows.load_id.duplicated(keep=False)
            & rows.load_id.notna()
            & rows.load_id.ne(""),
            "INPUT_DATE_INVALID": rows.day.isna() | ~raw_dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False),
            "INPUT_DISTANCE_INVALID": ~distance_valid,
            "INPUT_EQUIPMENT_UNKNOWN": ~rows.equipment.isin(EQUIPMENT),
            "INPUT_COORDINATES_INVALID": ~coordinates_valid,
            "INPUT_WEIGHT_OUT_OF_RANGE": weight_out_of_range,
            "INPUT_MARKET_INDEX_OUT_OF_RANGE": mi_out_of_range,
        },
        index=rows.index,
    ).fillna(False)
    rejected = input_checks.any(axis=1)
    quarantine = []
    for offset in np.flatnonzero(rejected.to_numpy()):
        quarantine.append(
            {
                "row": int(offset) + 2,
                "loadId": str(rows.load_id.iloc[offset]),
                "reasons": input_checks.columns[input_checks.iloc[offset]].tolist(),
            }
        )
    accepted = rows.loc[~rejected].copy()

    # Preserve the finite source value used for provenance before applying the replay policy.
    accepted["weight_source"] = accepted.weight
    accepted["weight"] = accepted.weight.where(accepted.weight.ne(0))
    accepted["market_index"] = accepted.market_index.where(accepted.market_index.gt(0))
    accepted["rpm"] = accepted.posted_rate / accepted.distance
    valid_rate = accepted.posted_rate.gt(0)

    if len(accepted) >= 50:
        lg = filter_training_labels(accepted)
        kept_ids = set(lg.clean_frame["load_id"].astype(str))
        accepted["eligible"] = valid_rate & accepted["load_id"].astype(str).isin(kept_ids)
    else:
        accepted["eligible"] = valid_rate & accepted.rpm.between(*LEGACY_RPM_BOUNDS, inclusive="neither")

    label_checks = {
        "LABEL_RATE_INVALID": int((~valid_rate).sum()),
        "LABEL_RPM_SUSPECT": int((valid_rate & ~accepted.eligible).sum()),
    }
    report = {
        "schemaVersion": SCHEMA_VERSION,
        "gateVersion": GATE_VERSION,
        "received": len(rows),
        "inputAccepted": len(accepted),
        "inputQuarantined": int(rejected.sum()),
        "labelAccepted": int(accepted.eligible.sum()),
        "rules": {
            **{code: int(count) for code, count in input_checks.sum().items()},
            **label_checks,
            "WEIGHT_SIGN_REPAIR": int(accepted.weight.lt(0).sum()),
            "WEIGHT_TRAIN_MEDIAN": int(accepted.weight.isna().sum()),
            "INDEX_SOURCE_MISSING": int(accepted.market_index.isna().sum()),
            "FEATURE_QUOTE_SIGNAL_BLOCKED": len(rows) if "quote_signal" in source.columns else 0,
        },
        "quarantine": quarantine,
    }
    return accepted, report
