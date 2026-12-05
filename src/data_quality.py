"""Input and label checks for the labeled Spotter pricing replay."""

from __future__ import annotations

import numpy as np
import pandas as pd


SCHEMA_VERSION = "freight-replay-schema-v1"
GATE_VERSION = "freight-data-gate-v1"
EQUIPMENT = {"Dry Van", "Flatbed", "Reefer"}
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
        rows.pickup_lat.between(-90, 90) & rows.delivery_lat.between(-90, 90)
        & rows.pickup_lon.between(-180, 180) & rows.delivery_lon.between(-180, 180)
    )
    input_checks = pd.DataFrame({
        "INPUT_IDENTITY_MISSING": missing_identity,
        "INPUT_LOAD_ID_DUPLICATE": rows.load_id.duplicated(keep=False) & rows.load_id.notna() & rows.load_id.ne(""),
        "INPUT_DATE_INVALID": rows.day.isna() | ~raw_dates.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False),
        "INPUT_DISTANCE_INVALID": ~rows.distance.gt(0),
        "INPUT_EQUIPMENT_UNKNOWN": ~rows.equipment.isin(EQUIPMENT),
        "INPUT_COORDINATES_INVALID": ~coordinates_valid,
    }, index=rows.index).fillna(False)
    rejected = input_checks.any(axis=1)
    quarantine = []
    for offset in np.flatnonzero(rejected.to_numpy()):
        quarantine.append({
            "row": int(offset) + 2,
            "loadId": str(rows.load_id.iloc[offset]),
            "reasons": input_checks.columns[input_checks.iloc[offset]].tolist(),
        })
    accepted = rows.loc[~rejected].copy()

    # Preserve the finite source value used for provenance before applying the replay policy.
    accepted["weight_source"] = accepted.weight
    # v1's feature processor still needs the original sign for the source-specific repair.
    accepted["weight"] = accepted.weight.where(accepted.weight.ne(0))
    accepted["market_index"] = accepted.market_index.where(accepted.market_index.gt(0))
    accepted["rpm"] = accepted.posted_rate / accepted.distance
    valid_rate = accepted.posted_rate.gt(0)
    accepted["eligible"] = valid_rate & accepted.rpm.between(1.30, 3.80, inclusive="neither")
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
