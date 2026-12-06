"""Build the dashboard's offline replay from the labeled development CSV."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_quality import gate_replay_data
from src.contracts import haversine_miles
from src.model import FreightRateModel


ROOT = Path(__file__).resolve().parents[1]
TRAIN_END = "2025-06-30"
CALIBRATION_END = "2025-08-31"
REPLAY_START = "2025-09-15"
ONE_DAY = pd.Timedelta(1, unit="D")
LANE = ["pickup", "delivery", "equipment"]


def date_text(day: pd.Timestamp) -> str:
    return day.strftime("%Y-%m-%d")


def quality(rows: pd.DataFrame) -> dict:
    if rows.empty:
        return dict.fromkeys(("missing", "snapshotMissing", "weightRepair", "distance", "suspect"))
    return {
        "missing": round(100 * float(rows.market_index.isna().mean()), 3),
        "snapshotMissing": round(100 * float(rows.snapshot_missing.mean()), 3),
        "weightRepair": round(100 * float((rows.weight.isna() | rows.weight.lt(0)).mean()), 3),
        "distance": round(float(rows.distance.median()), 1),
        "suspect": round(100 * float((~rows.eligible).mean()), 3),
    }


def metrics(rows: pd.DataFrame, prediction: str) -> dict:
    usable = rows.loc[rows.eligible]
    if usable.empty:
        return {"score": None, "mae": None, "bias": None, "n": 0, "total": len(rows)}
    error = usable[prediction] - usable.posted_rate
    return {
        "score": round(100 * float(np.clip(1 - error.abs().sum() / usable.posted_rate.sum(), 0, 1)), 4),
        "mae": round(float(error.abs().mean()), 2),
        "bias": round(float(error.mean()), 2),
        "n": len(usable),
        "total": len(rows),
    }


def preceding_days(rows: pd.DataFrame, stop: pd.Timestamp, count: int) -> pd.DataFrame:
    return rows.loc[rows.day.ge(stop - count * ONE_DAY) & rows.day.lt(stop)]


def city_neighborhoods(rows: pd.DataFrame) -> dict:
    columns = ["city", "lat", "lon"]
    endpoints = [
        rows[[name, f"{name}_lat", f"{name}_lon"]].set_axis(columns, axis="columns")
        for name in ("pickup", "delivery")
    ]
    # Keep cities with a single coordinate in the dataset for geographic matching.
    cities = pd.concat(endpoints).dropna().drop_duplicates().drop_duplicates("city", keep=False)
    lat, lon = cities.lat.to_numpy(), cities.lon.to_numpy()
    miles = haversine_miles(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    return {
        city: {peer: float(distance) for peer, distance in zip(cities.city, row) if 0 < distance <= 150}
        for city, row in zip(cities.city, miles)
    }


def reference_history(rows: pd.DataFrame, daily_index: pd.Series) -> dict:
    start = pd.Timestamp(REPLAY_START).replace(day=1) - pd.DateOffset(months=1)
    available_days = rows.loc[rows.day.ge(start) & rows.day.lt(rows.day.max())]
    history = {}
    for day, loads in available_days.groupby("day"):
        valid = loads.loc[loads.eligible]
        market = daily_index.get(day - ONE_DAY)
        history[date_text(day)] = {
            "excluded": len(loads) - len(valid),
            "market": float(market) if pd.notna(market) else None,
            "loads": [
                {
                    "id": row.load_id, "pickup": row.pickup, "delivery": row.delivery,
                    "equipment": row.equipment, "distance": row.distance, "postedRate": row.posted_rate,
                    "weight": float(row.weight) if pd.notna(row.weight) and row.weight > 0 else None,
                }
                for row in valid.itertuples()
            ],
        }
    return history


def build_snapshot(path: Path) -> dict:
    raw, gate = gate_replay_data(pd.read_csv(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    # Replay with a frozen daily snapshot derived from prior-day observations.
    daily_index = raw.groupby("day").market_index.mean()
    index_counts = raw.groupby("day").market_index.count()
    snapshot = raw.day.sub(ONE_DAY).map(daily_index)
    inputs = raw.assign(market_index=snapshot)
    # FreightRateModel quarantines suspect labels inside fit (6-MAD gate). Drop hard label errors first.
    train = inputs.loc[raw.date.le(TRAIN_END) & raw.posted_rate.gt(0)]
    if not train.eligible.any():
        raise ValueError("TRAIN_LABELS_UNAVAILABLE: no eligible training labels passed the replay gate")
    if not train.weight.notna().any() or not train.market_index.notna().any():
        raise ValueError("TRAIN_SOURCE_UNAVAILABLE: weight median and market index fallback need training data")
    model = FreightRateModel().fit(train)
    gate["trainInput"] = len(train)
    gate["trainAfterLabelGate"] = model.n_clean_train_
    scored = raw.loc[raw.date.gt(TRAIN_END)].copy()
    scored_inputs = inputs.loc[scored.index]
    scored["snapshot_missing"] = scored_inputs.market_index.isna()
    # strict=False returns NaN for rows the serving contract refuses; they must not reach the replay.
    # The replay keeps one model frozen from TRAIN_END through the end of the data, beyond the
    # serving horizon, to show how a stale model degrades; hence enforce_horizon=False.
    scored["prediction"] = model.predict(scored_inputs, strict=False, enforce_horizon=False)
    scored["outage"] = model.predict(
        scored_inputs.drop(columns="market_index"), strict=False, enforce_horizon=False
    )
    refused = scored.loc[scored.eligible, ["prediction", "outage"]].isna().any(axis=1)
    if refused.any():
        raise ValueError(f"SERVING_CONTRACT_REFUSED: {int(refused.sum())} eligible replay rows were refused by the model")

    calibration = scored.loc[scored.date.le(CALIBRATION_END) & scored.eligible]
    ratios = calibration.assign(ratio=calibration.posted_rate / calibration.prediction)
    bands = ratios.groupby("equipment").ratio.quantile([0.49, 0.5, 0.51]).unstack()
    calibration_counts = ratios.groupby("equipment").size()
    scored["replay"] = scored.prediction * scored.equipment.map(bands[0.5])
    scored["outage"] *= scored.equipment.map(bands[0.5])
    scored["bias_demo"] = scored.replay * 1.10

    # Use only predictions from the locked temporal MLP test set.
    mlp_path = ROOT / "reports" / "ml_load_table.csv.gz"
    evidence_path = ROOT / "reports" / "ml_data_kpis.json"
    modes = ["replay", "outage", "bias_demo"]
    evidence = json.loads(evidence_path.read_text()) if evidence_path.is_file() else {}
    ml_study = None
    if mlp_path.is_file() and evidence.get("sha256") == digest:
        ml_study = {key: evidence[key] for key in ("thresholds", "periods", "table_shape")}
        mlp_modes = ["pred_base", "pred_enriched"]
        mlp = pd.read_csv(mlp_path, usecols=["load_id", *mlp_modes]).set_index("load_id")
        required = scored.date.gt(CALIBRATION_END) & scored.eligible
        for mode in mlp_modes:
            scored[mode] = scored.load_id.map(mlp[mode])
            if not np.isfinite(scored.loc[required, mode]).all():
                raise ValueError(f"Incomplete held-out predictions for {mode}")
        modes.extend(mlp_modes)
    daily_scores = {
        date: {mode: metrics(group, mode) for mode in modes}
        for date, group in scored.loc[scored.date.gt(CALIBRATION_END)].groupby("date")
    }
    historical_lanes = set(raw.loc[raw.eligible, [*LANE, "day"]].itertuples(index=False, name=None))
    quotes = []
    monitor = {}
    for day, today in scored.loc[scored.date.ge(REPLAY_START)].groupby("day", sort=False):
        date = date_text(day)
        recent = preceding_days(scored, day, 7)
        prior = preceding_days(scored, day - 7 * ONE_DAY, 7)
        monitor[date] = {
            "quality": quality(recent),
            "modes": {
                mode: {"recent": metrics(recent, mode), "prior": metrics(prior, mode)}
                for mode in modes
            },
        }
        samples = []
        for quote in today.itertuples():
            keys = (quote.pickup, quote.delivery, quote.equipment)
            exact_matches = sum((*keys, day - offset * ONE_DAY) in historical_lanes for offset in (1, 7))
            market = snapshot.loc[quote.Index]

            quantiles = bands.loc[quote.equipment]
            samples.append((exact_matches, {
                "id": quote.load_id, "date": date, "pickup": quote.pickup, "delivery": quote.delivery,
                "equipment": quote.equipment, "distance": quote.distance,
                "band": [round(float(quote.prediction * ratio), 2) for ratio in quantiles],
                "market": float(market) if pd.notna(market) else None,
                "marketDate": date_text(day - ONE_DAY),
                "marketN": int(index_counts.get(day - ONE_DAY, 0)),
                "weightAction": "median" if pd.isna(quote.weight) else "abs" if quote.weight < 0 else "observed",
                "weightRaw": None if pd.isna(quote.weight_source) else float(quote.weight_source),
                "weightUsed": model.featurizer_.weight_median_ if pd.isna(quote.weight) else abs(float(quote.weight)),
                "calibrationN": int(calibration_counts.loc[quote.equipment]),
            }))

        # Include exact historical matches and a representative sparse-data example for each day.
        samples.sort(key=lambda sample: -sample[0])
        quotes.extend([*samples[:3], samples[-1]])

    quotes.sort(key=lambda sample: (sample[0], sample[1]["date"]), reverse=True)
    return {
        "dataVersion": digest[:12],
        "modelVersion": "ridge-tps-eb-replay-2025-06-30",
        "pipeline": {
            "source": f"data/{path.name}",
            "sha256": digest,
            "availability": "daily_replay_assumption",
            "features": "freight-v1-market-snapshot-d1",
            "fallbackRows": int(scored.snapshot_missing.sum()),
            "gate": gate,
        },
        "trainEnd": TRAIN_END,
        "calibrationEnd": CALIBRATION_END,
        "baseline": quality(scored.loc[scored.date.le(CALIBRATION_END)]),
        "quotes": [quote for _, quote in quotes],
        "referenceHistory": reference_history(raw, daily_index),
        "cityMiles": city_neighborhoods(raw),
        "monitor": monitor,
        "dailyScores": daily_scores,
        "mlStudy": ml_study,
    }


def main() -> None:
    snapshot = build_snapshot(ROOT / "data" / "train_test.csv")
    output = ROOT / "reports" / "pricing_dashboard_data.js"
    payload = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    output.write_text(f"globalThis.SPOTTER_PRICING_REPLAY = {payload};\n", encoding="utf-8")
    print(f"Saved {len(snapshot['quotes'])} quote scenarios and {len(snapshot['monitor'])} monitor dates to {output}")


if __name__ == "__main__":
    main()
