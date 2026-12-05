"""Statistics for evaluating forecasting / pricing models honestly.

Vendored from the forecast-evaluation skill so that training runs from a clean checkout.
Use it as ``from src import fstats as fs``; run ``python -m src.fstats selftest`` to
check the functions on synthetic data.

Every function takes plain arrays or Series so it works with any model.
Conventions: ``y`` is the realised value, ``p`` the prediction, errors are ``p - y``
(positive = over-forecast), log errors are ``log(p / y)``.
"""
from __future__ import annotations

from math import ceil
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Point metrics
# ---------------------------------------------------------------------------


def point_metrics(y, p, tol: float = 0.05) -> dict:
    """Return the metric set worth reporting together.

    Report bias next to MAE: when |bias| is close to MAE the error is a level shift,
    not noise, and the fix is recalibration or a missing level driver, not a bigger model.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    if y.shape != p.shape or not len(y):
        raise ValueError("y and p must be non-empty and the same shape")
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("non-finite values: count and report them instead of dropping silently")
    e = p - y
    rel = e / y
    wape = np.abs(e).sum() / y.sum()
    out = {
        "n": int(len(y)),
        "mae": float(np.abs(e).mean()),
        "rmse": float(np.sqrt((e ** 2).mean())),
        "bias": float(e.mean()),
        "bias_pct": float(100 * e.mean() / y.mean()),
        "wape_pct": float(100 * wape),
        "score": float(100 * max(0.0, 1 - wape)),
        "mape_pct": float(100 * np.abs(rel).mean()),
        f"within_{tol:g}": float(np.mean(np.abs(rel) <= tol)),
    }
    if (y > 0).all() and (p > 0).all():
        le = np.log(p / y)
        out.update(log_bias_pct=float(100 * le.mean()), log_sd_pct=float(100 * le.std(ddof=1)))
        out["level_share"] = float(abs(e.mean()) / max(np.abs(e).mean(), 1e-12))
    return out


def segment_table(frame: pd.DataFrame, y: str, p: str, by: str | list[str], tol: float = 0.05) -> pd.DataFrame:
    """Point metrics per segment, so a large group cannot hide a small bad one."""
    rows = []
    for key, g in frame.groupby(by, observed=True):
        rows.append({"segment": key, **point_metrics(g[y], g[p], tol)})
    return pd.DataFrame(rows).set_index("segment")


def horizon_bias(dates, y, p, cutoff, bucket_days: int = 7) -> pd.DataFrame:
    """Signed bias and MAPE by time since the training cutoff.

    A bias that grows with horizon is a level drift that averages hide; it adds up
    across the whole book while random noise cancels.
    """
    d = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    y, p = np.asarray(y, float), np.asarray(p, float)
    k = ((d - pd.Timestamp(cutoff)).dt.days - 1) // bucket_days + 1
    df = pd.DataFrame({"bucket": k, "rel": p / y - 1})
    return df.groupby("bucket").rel.agg(n="size", bias_pct=lambda r: 100 * r.mean(),
                                        mape_pct=lambda r: 100 * r.abs().mean())


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------

_STATS = ("mae", "rmse", "score", "bias", "mape")


def _fold_stat(stat: str, s: dict) -> np.ndarray:
    if stat == "mae":
        return s["abs"] / s["n"]
    if stat == "rmse":
        return np.sqrt(s["sq"] / s["n"])
    if stat == "score":
        return 100 * np.maximum(0, 1 - s["abs"] / s["y"])
    if stat == "bias":
        return s["e"] / s["n"]
    if stat == "mape":
        return 100 * s["ape"] / s["n"]
    raise ValueError(f"stat must be one of {_STATS}")


def paired_block_bootstrap(blocks, y, pred_a, pred_b, stat: str = "mae", folds=None,
                           reps: int = 2000, seed: int = 0, ci: float = 0.95) -> dict:
    """CI for stat(pred_b) - stat(pred_a), resampling whole blocks (e.g. days), paired by row.

    Why blocks: rows on the same day share market conditions, so the effective sample
    size is the number of days, not loads. Why one weight per block across folds:
    when rolling-origin folds overlap in calendar time, the same day must get the same
    multiplicity in every fold that contains it, otherwise the folds look independent
    and the interval is too narrow. The statistic is computed per fold and averaged
    across folds (matches "mean of k-fold RMSE").
    Returns point estimate (on the real data), bootstrap mean, CI and P(diff > 0).
    """
    blocks = pd.Series(np.asarray(blocks)).reset_index(drop=True)
    folds = pd.Series(np.zeros(len(blocks), int) if folds is None else np.asarray(folds))
    y, a, b = (np.asarray(v, float) for v in (y, pred_a, pred_b))
    ub, bidx = np.unique(blocks.to_numpy(), return_inverse=True)
    uf, fidx = np.unique(folds.to_numpy(), return_inverse=True)

    def sums(pred):
        e = pred - y
        cols = {"n": np.ones_like(y), "abs": np.abs(e), "sq": e ** 2, "e": e, "y": y, "ape": np.abs(e / y)}
        out = {}
        for k, v in cols.items():
            m = np.zeros((len(uf), len(ub)))
            np.add.at(m, (fidx, bidx), v)
            out[k] = m
        return out

    sa, sb = sums(a), sums(b)

    def diff(w):  # w: (reps, n_blocks) or (n_blocks,)
        w = np.atleast_2d(w)
        da = {k: w @ v.T for k, v in sa.items()}  # (reps, n_folds)
        db = {k: w @ v.T for k, v in sb.items()}
        return (_fold_stat(stat, db) - _fold_stat(stat, da)).mean(axis=1)

    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)), size=reps).astype(float)
    d = diff(w)
    lo, hi = np.quantile(d, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return {"stat": stat, "point": float(diff(np.ones(len(ub)))[0]), "boot_mean": float(d.mean()),
            "lo": float(lo), "hi": float(hi), "p_diff_gt_0": float(np.mean(d > 0)),
            "n_blocks": int(len(ub)), "n_folds": int(len(uf))}


def dm_test(loss_a, loss_b, h: int = 1) -> dict:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction.

    Pass losses already aggregated per time block (e.g. daily mean absolute error),
    in time order. Positive statistic = model b has higher loss. Use it as a second
    opinion next to the block bootstrap, not instead of it.
    """
    from scipy import stats

    d = np.asarray(loss_b, float) - np.asarray(loss_a, float)
    T = len(d)
    if T < 10:
        raise ValueError("need at least 10 blocks")
    dc = d - d.mean()
    gamma = [np.dot(dc[k:], dc[:T - k]) / T for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / T
    if var <= 0:
        raise ValueError("non-positive long-run variance; use the bootstrap instead")
    dm = d.mean() / np.sqrt(var)
    hln = dm * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    pval = 2 * stats.t.sf(abs(hln), df=T - 1)
    return {"T": T, "mean_diff": float(d.mean()), "dm": float(dm), "hln": float(hln), "p_value": float(pval)}


def seed_spread(run: Callable[[int], dict], seeds: Iterable[int] = range(5)) -> pd.DataFrame:
    """Run ``run(seed) -> metrics dict`` for several seeds and summarise.

    Report the range, and do not interpret the sign of a bias that flips across seeds.
    """
    tab = pd.DataFrame([{"seed": s, **run(s)} for s in seeds]).set_index("seed")
    summary = tab.agg(["mean", "std", "min", "max"])
    return pd.concat([tab, summary])


# ---------------------------------------------------------------------------
# Prediction intervals
# ---------------------------------------------------------------------------


def conformal_cutoff(scores, coverage: float) -> float:
    """Finite-sample split-conformal quantile of nonconformity scores (e.g. |log(p/y)|)."""
    v = np.asarray(scores, float)
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all():
        raise ValueError("expected a non-empty vector of finite scores")
    if not 0 < coverage < 1:
        raise ValueError("coverage must be in (0, 1)")
    rank = ceil((len(v) + 1) * coverage)
    return float("inf") if rank > len(v) else float(np.partition(v, rank - 1)[rank - 1])


def assert_disjoint(calibration_keys, test_keys, what: str = "keys") -> None:
    """Raise if calibration and test share any id / day / city.

    A shared key makes coverage look better than it will be in production.
    """
    shared = set(calibration_keys) & set(test_keys)
    if shared:
        raise ValueError(f"{len(shared)} {what} appear in both calibration and test, e.g. {sorted(shared)[:5]}")


def log_interval_coverage(y, p, q: float) -> float:
    """Share of y inside [p*exp(-q), p*exp(q)]."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs(np.log(p / y)) <= q))


# ---------------------------------------------------------------------------
# Validation design
# ---------------------------------------------------------------------------


def rolling_origin(frame: pd.DataFrame, date_col: str, cutoffs: Sequence[str],
                   fit_predict: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
                   gap_days: int = 0, horizon_days: int = 61) -> pd.DataFrame:
    """Expanding-window backtest: train on dates <= cutoff, test on
    (cutoff + gap, cutoff + gap + horizon]. ``gap_days`` reproduces the delay between
    the end of training data and the first forecast in deployment.
    Returns the test rows with columns ``fold``, ``cutoff`` and ``pred``.
    """
    d = pd.to_datetime(frame[date_col])
    out = []
    for c in cutoffs:
        c = pd.Timestamp(c)
        start, stop = c + pd.Timedelta(gap_days, "D"), c + pd.Timedelta(gap_days + horizon_days, "D")
        train, test = frame[d <= c], frame[(d > start) & (d <= stop)]
        if train.empty or test.empty:
            raise ValueError(f"empty train or test for cutoff {c.date()}")
        if pd.to_datetime(train[date_col]).max() >= pd.to_datetime(test[date_col]).min():
            raise ValueError("train and test overlap in time")
        pred = np.asarray(fit_predict(train, test), float)
        out.append(test.assign(fold=f"cut_{c:%Y%m%d}", cutoff=c, pred=pred))
    return pd.concat(out)


# ---------------------------------------------------------------------------
# From prediction to decision / monitoring
# ---------------------------------------------------------------------------


def online_level_recalibration(dates, y, p, window: int = 7, lag: int = 1, min_n: int = 200,
                               history: pd.DataFrame | None = None) -> np.ndarray:
    """Multiply each day's predictions by exp(mean log(y/p)) of labels known by then.

    Labels for day t are assumed available on day t + lag. ``history`` (columns
    date, y, p) seeds the window before the first evaluated day. Days with fewer than
    ``min_n`` labels in the window are left uncorrected.
    """
    cur = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates).reset_index(drop=True)),
                        "y": np.asarray(y, float), "p": np.asarray(p, float)})
    allrows = cur if history is None else pd.concat([history.assign(date=pd.to_datetime(history.date)), cur])
    allrows = allrows.assign(lr=np.log(allrows.y / allrows.p))
    daily = allrows.groupby("date").lr.agg(["sum", "count"])
    factor = {}
    for d in cur.date.unique():
        lo, hi = d - pd.Timedelta(lag + window - 1, "D"), d - pd.Timedelta(lag, "D")
        w = daily.loc[(daily.index >= lo) & (daily.index <= hi)]
        factor[d] = w["sum"].sum() / w["count"].sum() if w["count"].sum() >= min_n else 0.0
    return cur.p.to_numpy() * np.exp(cur.date.map(factor).to_numpy())


def shift_sensitivity(y, p, threshold: float = 95.0, grid: Sequence[float] | None = None) -> dict:
    """How large a systematic shift must be before score = 100*(1-WAPE) crosses ``threshold``.

    If the answer is several percent, a WAPE threshold alert is blind to drifts that
    already cost real money; monitor signed bias with CUSUM/EWMA as well.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    grid = np.round(np.arange(0.0, 0.2001, 0.001), 4) if grid is None else np.asarray(grid)

    def score(m):
        return 100 * max(0.0, 1 - np.abs(p * m - y).sum() / y.sum())

    up = next((g for g in grid if score(1 + g) < threshold), None)
    down = next((g for g in grid if score(1 - g) < threshold), None)
    up = None if up is None else float(up)
    down = None if down is None else float(down)
    return {"base_score": float(score(1.0)), "threshold": threshold,
            "over_forecast_shift_to_alert": up, "under_forecast_shift_to_alert": down,
            "book_value": float(y.sum())}


def cusum(series, target: float = 0.0, k: float = 0.5, h: float = 4.0, sigma: float | None = None) -> pd.DataFrame:
    """Two-sided tabular CUSUM on a per-period signal (e.g. daily mean log error).

    k and h are in units of sigma (NIST defaults: k=0.5 detects ~1 sigma shifts, h=4-5).
    """
    x = pd.Series(series, dtype=float)
    s = x.std(ddof=1) if sigma is None else sigma
    z = (x - target) / s
    hi = lo = 0.0
    rows = []
    for t, v in z.items():
        hi, lo = max(0.0, hi + v - k), max(0.0, lo - v - k)
        rows.append({"t": t, "z": v, "c_plus": hi, "c_minus": lo, "alarm": hi > h or lo > h})
    return pd.DataFrame(rows).set_index("t")


# ---------------------------------------------------------------------------
# Counterfactual / RCA helpers
# ---------------------------------------------------------------------------


def support_check(counterfactual_values, observed_values) -> dict:
    """Share of counterfactual inputs outside the observed range of the evaluated period.

    A counterfactual outside the support measures model extrapolation, not the
    contribution of the feature (Hooker, Mentch & Zhou 2021).
    """
    c, o = np.asarray(counterfactual_values, float), np.asarray(observed_values, float)
    o = o[np.isfinite(o)]
    lo, hi = o.min(), o.max()
    return {"observed_min": float(lo), "observed_max": float(hi),
            "share_outside": float(np.mean((c < lo) | (c > hi)))}


def decompose_gap(y, steps: Sequence[tuple[str, np.ndarray]], metric: str = "mae") -> pd.DataFrame:
    """Stepwise decomposition of an error gap along an ordered chain of predictions.

    Example chain: [("baseline", p0), ("retrained, feature frozen", p1),
    ("feature at period level", p2), ("feature daily value", p3)].
    Each row gives the metric and the reduction from the previous step with its share.
    """
    y = np.asarray(y, float)
    vals = []
    for name, p in steps:
        e = np.asarray(p, float) - y
        vals.append((name, float(np.abs(e).mean() if metric == "mae" else np.sqrt((e ** 2).mean()))))
    total = vals[0][1] - vals[-1][1]
    rows = []
    for i, (name, v) in enumerate(vals):
        red = 0.0 if i == 0 else vals[i - 1][1] - v
        rows.append({"step": name, metric: v, "reduction": red,
                     "share_of_total": (red / total if total and i else np.nan)})
    return pd.DataFrame(rows).set_index("step")


# ---------------------------------------------------------------------------
# General statistics used during modelling
# ---------------------------------------------------------------------------


def variance_components(groups, values) -> dict:
    """One-way random-effects decomposition (ANOVA method of moments).

    Returns within-group variance sigma2, between-group variance tau2, the
    intraclass correlation and the optimal shrinkage constant k = sigma2 / tau2, so a
    group with n observations should get weight n / (n + k) on its own mean.
    Use out-of-sample residuals of the base model as ``values`` to size a group
    (lane, store, city) adjustment instead of hard-coding k.
    """
    df = pd.DataFrame({"g": np.asarray(groups), "v": np.asarray(values, float)})
    stats_ = df.groupby("g").v.agg(["size", "mean", "var"])
    N, G = stats_["size"].sum(), len(stats_)
    if G < 2 or N - G < 1:
        raise ValueError("need at least two groups and some groups with repeated observations")
    # singleton groups add nothing to the within sum of squares or its df, but count in MSB
    sigma2 = ((stats_["size"] - 1) * stats_["var"].fillna(0)).sum() / (N - G)
    grand = (stats_["size"] * stats_["mean"]).sum() / N
    msb = (stats_["size"] * (stats_["mean"] - grand) ** 2).sum() / (G - 1)
    n0 = (N - (stats_["size"] ** 2).sum() / N) / (G - 1)
    tau2 = max(0.0, (msb - sigma2) / n0)
    return {"groups": int(G), "n0": float(n0), "sigma2": float(sigma2), "tau2": float(tau2),
            "icc": float(tau2 / (tau2 + sigma2)) if tau2 + sigma2 else 0.0,
            "k": float(sigma2 / tau2) if tau2 > 0 else float("inf")}


def calibration_slope(needed, applied) -> dict:
    """Regress the correction that was needed (out of sample) on the adjustment applied.

    slope ~ 1: the adjustment is calibrated; < 1: over-confident (shrink more);
    > 1: over-shrunk (shrink less); ~ 0: the adjustment is noise.
    """
    x, y = np.asarray(applied, float), np.asarray(needed, float)
    xc = x - x.mean()
    slope = float(np.dot(xc, y - y.mean()) / np.dot(xc, xc))
    return {"slope": slope, "corr": float(np.corrcoef(x, y)[0, 1]), "n": int(len(x))}


def holm(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error) for many comparisons."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def collinearity(frame: pd.DataFrame) -> dict:
    """Condition number of the standardised design and VIF per column.

    Condition number > 30 or VIF > 10 means coefficients are unstable and the model
    will extrapolate badly when the correlated columns decouple (e.g. odd geometry).
    """
    X = frame.astype(float).dropna()
    Z = (X - X.mean()) / X.std(ddof=0).replace(0, np.nan)
    Z = Z.dropna(axis=1)
    cond = float(np.linalg.cond(Z.to_numpy()))
    inv = np.linalg.pinv(np.corrcoef(Z.to_numpy(), rowvar=False))
    vif = pd.Series(np.diag(inv), index=Z.columns).sort_values(ascending=False)
    return {"condition_number": cond, "vif": vif}


def psi(expected, actual, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index between a reference (train) and a new sample.

    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift.
    Bins are reference quantiles, so the index is scale free. Empty bins are floored at
    ``eps``; the value grows with the number of emptied bins, so read it with the KS
    statistic and the range overlap rather than as a precise magnitude.
    """
    e = np.asarray(expected, float)
    a = np.asarray(actual, float)
    e, a = e[np.isfinite(e)], a[np.isfinite(a)]
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, eps, None), np.clip(pa, eps, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


# ---------------------------------------------------------------------------
# Self test
# ---------------------------------------------------------------------------


def _selftest() -> None:
    rng = np.random.default_rng(1)
    days = np.repeat(pd.date_range("2025-01-01", periods=120), 50)
    day_shock = np.repeat(rng.normal(0, 0.01, 120), 50)
    y = 1000 * np.exp(rng.normal(0, 0.02, len(days)) + day_shock)
    pa = 1000 * np.ones(len(days))
    pb = pa * 1.01
    m = point_metrics(y, pb)
    assert 0.9 < m["bias_pct"] < 1.1 + 0.5, m
    r = paired_block_bootstrap(days, y, pa, pb, "bias", reps=500)
    assert r["lo"] < 10.1 < r["hi"] + 1 and r["point"] > 9, r
    folds = np.where(days < pd.Timestamp("2025-03-01"), "f1", "f2")
    r2 = paired_block_bootstrap(days, y, pa, pb, "mae", folds=folds, reps=300)
    assert np.isfinite(r2["lo"])
    # conformal: coverage on fresh data close to nominal
    s_cal, s_test = np.abs(rng.normal(0, 0.02, 2000)), np.abs(rng.normal(0, 0.02, 20000))
    q = conformal_cutoff(s_cal, 0.9)
    assert 0.88 < np.mean(s_test <= q) < 0.92
    try:
        assert_disjoint([1, 2, 3], [3, 4])
        raise AssertionError("overlap not detected")
    except ValueError:
        pass
    # recalibration removes a constant 5% level error
    adj = online_level_recalibration(days, y, pa * 1.05, window=7, lag=1, min_n=100)
    assert abs(point_metrics(y[700:], adj[700:])["bias_pct"]) < 0.5
    ss = shift_sensitivity(y, pa)
    assert ss["over_forecast_shift_to_alert"] is not None
    sc = support_check([2.0, 0.5], [0.8, 1.2])
    assert sc["share_outside"] == 1.0
    dg = decompose_gap(y, [("a", pa * 1.1), ("b", pa * 1.05), ("c", pa)])
    assert abs(dg.share_of_total.iloc[1:].sum() - 1) < 1e-9
    daily_a = pd.Series(np.abs(pa - y)).groupby(days).mean().to_numpy()
    daily_b = pd.Series(np.abs(pb - y)).groupby(days).mean().to_numpy()
    assert dm_test(daily_a, daily_b)["T"] == 120
    cs = cusum(pd.Series(np.r_[np.zeros(30), np.ones(30)] * 0.01 + rng.normal(0, 0.01, 60)), sigma=0.01)
    assert cs.alarm.iloc[40:].any() and not cs.alarm.iloc[:25].any()
    # variance components recover tau2 / sigma2 = 0.5^2 / 1^2
    g = np.repeat(np.arange(400), 10)
    v = np.repeat(rng.normal(0, 0.5, 400), 10) + rng.normal(0, 1.0, 4000)
    vc = variance_components(g, v)
    assert 3.0 < vc["k"] < 5.5 and 0.15 < vc["icc"] < 0.25, vc
    xs = rng.normal(0, 1, 3000)
    assert abs(calibration_slope(0.8 * xs + rng.normal(0, 0.1, 3000), xs)["slope"] - 0.8) < 0.05
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    a1 = rng.normal(0, 1, 2000)
    col = collinearity(pd.DataFrame({"a": a1, "b": a1 + rng.normal(0, 0.05, 2000), "c": rng.normal(0, 1, 2000)}))
    assert col["vif"]["a"] > 10 and col["vif"]["c"] < 2
    assert psi(rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)) < 0.02
    assert psi(rng.normal(0, 1, 5000), rng.normal(1, 1, 5000)) > 0.25
    print("fstats selftest: all checks passed")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        _selftest()
    else:
        print(__doc__)
