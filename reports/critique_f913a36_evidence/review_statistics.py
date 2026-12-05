"""Statistical utilities shared by the Spotter review experiments."""

from math import ceil

import numpy as np
import pandas as pd


def conformal_cutoff(scores, coverage):
    """Return the finite-sample order statistic for absolute log residuals."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty vector of finite calibration scores")
    if not 0 < coverage < 1:
        raise ValueError("Expected coverage between zero and one")
    rank = ceil((len(values) + 1) * coverage)
    if rank > len(values):
        return np.inf
    return np.partition(values, rank - 1)[rank - 1]


def paired_day_bootstrap(rows, repetitions=2000):
    """Share each calendar day's multiplicity across all overlapping folds."""
    days = pd.DatetimeIndex(sorted(rows.dt.unique()))
    weights = np.zeros((repetitions, len(days)))
    rng = np.random.default_rng(0)
    for month in days.to_period("M").unique():
        positions = np.flatnonzero(days.to_period("M") == month)
        weights[:, positions] = rng.multinomial(len(positions), np.full(len(positions), 1 / len(positions)), size=repetitions)

    differences = []
    for _, fold in rows.groupby("split"):
        daily = fold.groupby("dt")[["n", "se0", "se1"]].sum().reindex(days, fill_value=0)
        counts, se0, se1 = (weights @ daily.to_numpy()).T
        differences.append(np.sqrt(se1 / counts) - np.sqrt(se0 / counts))
    rmse = np.mean(differences, axis=0)
    if "ape0" not in rows:
        return rmse, None
    daily = rows.groupby("dt")[["n", "ape0", "ape1"]].sum().reindex(days)
    counts, ape0, ape1 = (weights @ daily.to_numpy()).T
    return rmse, (ape1 - ape0) / counts
