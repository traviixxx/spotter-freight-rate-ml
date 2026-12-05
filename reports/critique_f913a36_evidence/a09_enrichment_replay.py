"""Compare three market-index policies on the same labeled quotes as the dashboard."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data_quality import gate_replay_data
from src.generate_pricing_dashboard import CALIBRATION_END, TRAIN_END, metrics
from src.model import HybridFreightRateModel


def replay(path: Path) -> None:
    source = pd.read_csv(path)
    raw, gate = gate_replay_data(source)
    print(f"dataset_sha256={hashlib.sha256(path.read_bytes()).hexdigest()} schema={gate['schemaVersion']} gate={gate['gateVersion']}")
    print(f"received={gate['received']} input_accepted={gate['inputAccepted']} eligible_labels={gate['labelAccepted']}")
    for changes in (
        {"distance": 0}, {"equipment": "Step Deck"}, {"market_index": 9},
        {"weight": 480000}, {"pickup_lat": 0, "pickup_lon": 0},
    ):
        _, probe = gate_replay_data(source.iloc[:1].assign(**changes))
        reasons = [reason for row in probe["quarantine"] for reason in row["reasons"]]
        print(f"isolated_gate_probe={changes} accepted={probe['inputAccepted']} reasons={reasons}")
    print(f"train_through={TRAIN_END} calibration_through={CALIBRATION_END} seed=42 target=posted_rate source_available_at=unknown (D-1 assumption)")
    daily = raw.groupby("day").market_index.mean().asfreq("D")
    prior = daily.shift(1)
    # As in A06, subtract the previous weekday's mean level from today's.
    # During fit only earlier observations are visible. Freeze levels after fit.
    correction = pd.Series(0.0, index=daily.index)
    history = daily.loc[:TRAIN_END]
    for day in daily.index:
        known = history.loc[history.index < day]
        levels = known.groupby(known.index.dayofweek).mean()
        weekday = day.dayofweek
        change = levels.get(weekday, np.nan) - levels.get((weekday - 1) % 7, np.nan)
        if pd.notna(change):
            correction.loc[day] = change
    snapshots = {"d1": prior, "d1_weekday": prior + correction}
    labels = raw.loc[raw.date.gt(TRAIN_END)].copy()
    calibration = labels.date.le(CALIBRATION_END) & labels.eligible
    for name, snapshot in snapshots.items():
        inputs = raw.assign(market_index=raw.day.map(snapshot))
        train = inputs.loc[raw.date.le(TRAIN_END) & raw.posted_rate.gt(0)]
        model = HybridFreightRateModel(gbdt_seeds=(42,)).fit(train)
        scored_inputs = inputs.loc[labels.index]
        prediction = pd.Series(model.predict(scored_inputs), index=labels.index)
        ratio = labels.posted_rate.loc[calibration] / prediction.loc[calibration]
        median = ratio.groupby(labels.equipment.loc[calibration]).median()
        multiplier = labels.equipment.map(median)
        labels[name] = prediction * multiplier
        if name == "d1":
            labels["outage"] = model.predict(scored_inputs.drop(columns="market_index")) * multiplier

    periods = [
        ("2025-09-01", "2025-10-31"),
        ("2025-10-11", "2025-10-17"),
        ("2025-10-18", "2025-10-24"),
    ]
    for start, end in periods:
        cohort = labels.loc[labels.date.between(start, end)]
        for mode in ("outage", "d1", "d1_weekday"):
            if not np.isfinite(cohort[mode]).all():
                raise ValueError(f"Incomplete predictions in {mode} for {start}..{end}")
            result = metrics(cohort, mode)
            print(f"{start}..{end} {mode:12s} n={result['n']}/{result['total']} score={result['score']:.2f}% MAE_USD={result['mae']:.2f} bias_USD={result['bias']:+.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "train_test.csv")
    replay(parser.parse_args().data)
