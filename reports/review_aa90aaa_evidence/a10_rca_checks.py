"""Stress-test the RCA in commit aa90aaa: seed variance, competing root causes,
counterfactual design, day-block uncertainty and alert timing.

Usage: python -I a10_rca_checks.py <snapshot of aa90aaa>
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

ROOT = sys.argv[1]
sys.path.insert(0, ROOT)

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from src.evaluate_tabular_mlp import CAT, EXTRA, NUM, evaluate, prepare  # noqa: E402

warnings.simplefilter("ignore")
pd.set_option("display.width", 220)
W = (32, 16)  # width selected by the commit for both arms


def fit(train: pd.DataFrame, columns: list[str], seed: int = 42):
    """Same pipeline as src.evaluate_tabular_mlp.fit, with the seed exposed."""
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    pre = ColumnTransformer([("num", numeric, columns),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    reg = make_pipeline(pre, TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=W, max_iter=120, alpha=.003, batch_size=256, random_state=seed),
        transformer=StandardScaler()))
    reg.fit(train, np.log(train.posted_rate / train.distance))
    return reg


def price(model, frame: pd.DataFrame) -> pd.Series:
    return pd.Series(frame.distance.values * np.exp(model.predict(frame)), index=frame.index)


def short(m: dict) -> str:
    return f"score={m['score']:.2f}% MAE=${m['mae']:.2f} bias=${m['bias']:+.2f} within5%={m['within_5pct'] * 100:.2f}%"


def score_of(y: np.ndarray, p: np.ndarray) -> float:
    return 100 * max(0.0, 1 - np.abs(p - y).sum() / y.sum())


with threadpool_limits(limits=2):
    src = pd.read_csv(f"{ROOT}/data/train_test.csv")
    rows, _ = prepare(src)
    daily = rows.groupby("day").market_index.mean()
    rows["index_d1"] = (rows.day - pd.Timedelta(1, unit="D")).map(daily)
    rows["index_d1_missing"] = rows.index_d1.isna().astype(int)
    rows["index_d0"] = rows.day.map(daily)
    sets = {k: v.copy() for k, v in rows[rows.eligible].groupby("split")}
    tr, va, te = sets["train"], sets["validation"], sets["test"]
    y = te.posted_rate.values
    print(f"cohorts: train={len(tr)} validation={len(va)} test={len(te)} test_days={te.day.nunique()} mean test price=${y.mean():,.2f}")
    print(f"mean index_d1 by split: train={tr.index_d1.mean():.3f} validation={va.index_d1.mean():.3f} test={te.index_d1.mean():.3f}")

    print("\n" + "=" * 100)
    print("1. REPRODUCTION (seed 42) AND SEED VARIANCE (same data, same width, 11 seeds)")
    arms = {"base": NUM, "enriched": NUM + EXTRA}
    models42, preds42 = {}, {}
    for arm, cols in arms.items():
        models42[arm] = fit(tr, cols, 42)
        preds42[arm] = price(models42[arm], te)
        print(f"   {arm:9s} seed 42: {short(evaluate(te, preds42[arm]))}")
    seeds = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 42]
    seed_tab = []
    for s in seeds:
        r = {"seed": s}
        for arm, cols in arms.items():
            m = evaluate(te, price(fit(tr, cols, s), te))
            r[f"{arm}_score"], r[f"{arm}_mae"], r[f"{arm}_bias"] = m["score"], m["mae"], m["bias"]
        seed_tab.append(r)
    seed_tab = pd.DataFrame(seed_tab).set_index("seed")
    print(seed_tab.round(2).to_string())
    for c in seed_tab.columns:
        print(f"   {c:15s} mean={seed_tab[c].mean():8.2f} sd={seed_tab[c].std():6.2f} min={seed_tab[c].min():8.2f} max={seed_tab[c].max():8.2f}")
    gap = seed_tab.enriched_score - seed_tab.base_score
    print(f"   enriched - base score gap across seeds: mean={gap.mean():.2f} pp, min={gap.min():.2f}, max={gap.max():.2f}")

    print("\n" + "=" * 100)
    print("2. COMPETING ROOT CAUSES FOR THE BASE MODEL'S +$256 BIAS (seed 42; 5-seed mean in brackets)")
    no_trend = [c for c in NUM if c != "day_number"]
    variants = {
        "base (as committed)": NUM,
        "base without day_number trend": no_trend,
        "enriched (as committed)": NUM + EXTRA,
        "enriched without day_number trend": no_trend + EXTRA,
        "same-day index instead of D-1": NUM + ["index_d0"],
    }
    variant_preds = {}
    for name, cols in variants.items():
        p = price(fit(tr, cols, 42), te)
        variant_preds[name] = p
        five = np.mean([evaluate(te, price(fit(tr, cols, s), te))["score"] for s in range(5)])
        print(f"   {name:36s} {short(evaluate(te, p))}  [5-seed score {five:.2f}%]")

    print("\n   2b. Level recalibration that the hybrid baseline (A09) receives but the MLPs do not:")
    print("       per-equipment median of posted_rate / prediction on validation labels (Jul-Aug), applied to test")
    calibrated = {}
    for arm in arms:
        pv = price(models42[arm], va)
        mult = (va.posted_rate / pv).groupby(va.equipment).median()
        calibrated[arm] = preds42[arm] * te.equipment.map(mult)
        print(f"   {arm:9s} + A09-style calibration: {short(evaluate(te, calibrated[arm]))}  multipliers={mult.round(4).to_dict()}")

    print("\n   2c. Online level recalibration from labels (trailing 7 days, labels known next day, no index at all):")
    for arm in arms:
        p = preds42[arm]
        lr = np.log(te.posted_rate / p)
        by_day = lr.groupby(te.day).agg(["sum", "count"])
        days = by_day.index
        corr = {}
        # seed the window with the last validation week so day 1 of test is also corrected
        pv = price(models42[arm], va)
        lv = np.log(va.posted_rate / pv).groupby(va.day).agg(["sum", "count"])
        hist = pd.concat([lv, by_day])
        for d in days:
            w = hist.loc[(hist.index >= d - pd.Timedelta(7, unit="D")) & (hist.index <= d - pd.Timedelta(1, unit="D"))]
            corr[d] = w["sum"].sum() / w["count"].sum()
        adj = p * np.exp(te.day.map(corr))
        print(f"   {arm:9s} + 7-day online level correction: {short(evaluate(te, adj))}")

    print("\n   2d. How much of the base error is a single level shift? (oracle: remove the test-period mean log error)")
    for arm in arms:
        p = preds42[arm]
        lr = np.log(te.posted_rate / p)
        print(f"   {arm:9s} mean log error={lr.mean() * 100:+.2f}%  SD around it={lr.std() * 100:.2f}%  "
              f"score after oracle level shift={score_of(y, p.values * np.exp(lr.mean())):.2f}%")

    print("\n" + "=" * 100)
    print("3. COUNTERFACTUAL DESIGN ON THE FITTED ENRICHED NETWORK (weights frozen)")
    m = models42["enriched"]
    base_pred = preds42["enriched"]
    pre_cut = daily.loc["2025-08-04":"2025-08-31"]
    scenarios = {
        "actual D-1 (as committed)": te.index_d1,
        "train median (as committed)": pd.Series(tr.index_d1.median(), index=te.index),
        "test-period mean (right level, no daily variation)": pd.Series(te.index_d1.mean(), index=te.index),
        "last 28 days before test (known at cutoff)": pd.Series(pre_cut.mean(), index=te.index),
        "trailing 7-day mean of daily index up to D-1": (te.day - pd.Timedelta(1, unit="D")).map(daily.rolling(7).mean()),
    }
    cf = {}
    for name, value in scenarios.items():
        p = price(m, te.assign(index_d1=value.values))
        cf[name] = p
        print(f"   {name:52s} index mean={value.mean():.3f}  {short(evaluate(te, p))}")
    rng = np.random.RandomState(0)
    perm = [evaluate(te, price(m, te.assign(index_d1=rng.permutation(te.index_d1.values)))) for _ in range(5)]
    print(f"   {'permuted within test (5 draws, mean)':52s} index mean={te.index_d1.mean():.3f}  "
          f"score={np.mean([p['score'] for p in perm]):.2f}% MAE=${np.mean([p['mae'] for p in perm]):.2f}")
    print(f"   decomposition of the committed 202.23 USD gap (base -> enriched):")
    mae = lambda p: float(np.mean(np.abs(p.values - y)))  # noqa: E731
    mb, mm, me = mae(preds42["base"]), mae(cf["train median (as committed)"]), mae(base_pred)
    print(f"      retraining with the index (index frozen at train median): {mb - mm:7.2f} USD ({(mb - mm) / (mb - me) * 100:.0f}%)")
    print(f"      feeding the actual D-1 value to the same weights:         {mm - me:7.2f} USD ({(mm - me) / (mb - me) * 100:.0f}%)")
    mlev = mae(cf["test-period mean (right level, no daily variation)"])
    print(f"      of the latter, right LEVEL only (test mean):              {mm - mlev:7.2f} USD; daily VARIATION adds {mlev - me:6.2f} USD")

    print("\n" + "=" * 100)
    print("4. UNCERTAINTY: day-block bootstrap over the 61 test days (2,000 draws, paired by load)")
    frame = pd.DataFrame({"day": te.day.values, "y": y,
                          "base": preds42["base"].values, "enr": base_pred.values,
                          "med": cf["train median (as committed)"].values,
                          "lvl": cf["test-period mean (right level, no daily variation)"].values,
                          "base_cal": calibrated["base"].values, "enr_cal": calibrated["enriched"].values})
    g = {d: x for d, x in frame.groupby("day")}
    keys = list(g)
    B = 2000
    stats = {k: [] for k in ("score_enr", "score_gap", "delta_I", "daily_var", "within5_enr", "cal_gap")}
    for _ in range(B):
        s = pd.concat([g[keys[i]] for i in rng.randint(0, len(keys), len(keys))])
        sc = lambda c: score_of(s.y.values, s[c].values)  # noqa: E731
        stats["score_enr"].append(sc("enr"))
        stats["score_gap"].append(sc("enr") - sc("base"))
        stats["delta_I"].append(np.mean(np.abs(s.med - s.y)) - np.mean(np.abs(s.enr - s.y)))
        stats["daily_var"].append(np.mean(np.abs(s.lvl - s.y)) - np.mean(np.abs(s.enr - s.y)))
        stats["within5_enr"].append(100 * np.mean(np.abs(s.enr / s.y - 1) <= .05))
        stats["cal_gap"].append(sc("enr_cal") - sc("base_cal"))
    for k, v in stats.items():
        v = np.array(v)
        print(f"   {k:12s} mean={v.mean():8.3f}  95% CI [{np.quantile(v, .025):8.3f}, {np.quantile(v, .975):8.3f}]")
    print("   (seed variance from section 1 is NOT included in these intervals)")

    print("\n" + "=" * 100)
    print("5. WHEN WOULD THE COMMIT'S OWN ALERT RULE HAVE FIRED FOR THE BASE MLP?")
    pv_base = price(models42["base"], va)
    both = pd.concat([pd.DataFrame({"day": va.day, "y": va.posted_rate, "p": pv_base, "split": "validation"}),
                      pd.DataFrame({"day": te.day, "y": te.posted_rate, "p": preds42["base"], "split": "test"})])
    ds = both.groupby(["split", "day"]).apply(lambda x: score_of(x.y.values, x.p.values), include_groups=False)
    for split in ("validation", "test"):
        v = ds.loc[split]
        print(f"   {split:10s} daily score min={v.min():.2f}% max={v.max():.2f}% mean={v.mean():.2f}%  days >95%: {(v > 95).sum()}/{len(v)}")
    t = both[both.split == "test"]
    start = t.day.min()
    for k in range(0, 8):
        w1 = t[(t.day >= start + pd.Timedelta(7 * k, unit="D")) & (t.day < start + pd.Timedelta(7 * (k + 1), unit="D"))]
        w2 = t[(t.day >= start + pd.Timedelta(7 * (k + 1), unit="D")) & (t.day < start + pd.Timedelta(7 * (k + 2), unit="D"))]
        s1, s2 = score_of(w1.y.values, w1.p.values), score_of(w2.y.values, w2.p.values)
        if len(w1) >= 200 and len(w2) >= 200 and s1 <= 95 and s2 <= 95:
            print(f"   rule (two consecutive 7-day windows <=95%, >=200 labels) first met on {w2.day.max().date()} "
                  f"(windows {w1.day.min().date()}..{w2.day.max().date()}: {s1:.2f}%, {s2:.2f}%)")
            break
    print(f"   validation-period score of the base arm (already used for width selection): "
          f"{score_of(va.posted_rate.values, pv_base.values):.2f}%")

    print("\n" + "=" * 100)
    print("6. ENRICHED MLP vs NOISE: per-load error tails on test")
    lr = np.log(base_pred / te.posted_rate)
    print(f"   log error mean={lr.mean() * 100:+.2f}%  SD={lr.std() * 100:.2f}%  |%err| P50={np.quantile(np.abs(base_pred / te.posted_rate - 1), .5) * 100:.2f}% "
          f"P90={np.quantile(np.abs(base_pred / te.posted_rate - 1), .9) * 100:.2f}%  share >5%={np.mean(np.abs(base_pred / te.posted_rate - 1) > .05) * 100:.2f}%")
    print(f"   if errors were N(0, 1.45%) (noise floor measured from same-lane/day pairs) the share >5% would be "
          f"{2 * (1 - __import__('scipy.stats', fromlist=['norm']).norm.cdf(np.log(1.05) / .0145)) * 100:.3f}%")

    print("\n" + "=" * 100)
    print("7. SENSITIVITY OF THE 95% ALERT: weekly scores and the level shift needed to cross it")
    weekly = pd.DataFrame({"day": te.day.values, "y": y, "enr": base_pred.values,
                           "base_nt": variant_preds["base without day_number trend"].values})
    weekly["week"] = (weekly.day - weekly.day.min()).dt.days // 7
    wk = weekly[weekly.week < 8].groupby("week").apply(
        lambda x: pd.Series({"n": len(x), "enriched": score_of(x.y.values, x.enr.values),
                             "base_no_trend": score_of(x.y.values, x.base_nt.values)}), include_groups=False)
    print(wk.round(2).to_string())
    for b in (0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06):
        lo = score_of(y, base_pred.values * (1 - b))
        hi = score_of(y, base_pred.values * (1 + b))
        print(f"   enriched predictions shifted by -{b * 100:.1f}% / +{b * 100:.1f}%: score {lo:.2f}% / {hi:.2f}%  "
              f"(systematic error on the test book: ${b * y.sum():,.0f})")
