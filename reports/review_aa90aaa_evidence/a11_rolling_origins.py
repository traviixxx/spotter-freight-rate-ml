"""Does the base-vs-enriched conclusion hold across training cutoffs, or only for Sep-Oct?

Same pipeline and width as the commit; for each cutoff T, train on dates <= T and score the
eligible loads in months T+3..T+4 (the commit's gap between train end and test start).
Usage: python -I a11_rolling_origins.py <snapshot of aa90aaa>
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

ROOT = sys.argv[1]
sys.path.insert(0, ROOT)

from threadpoolctl import threadpool_limits  # noqa: E402

from src.evaluate_tabular_mlp import EXTRA, NUM, evaluate, prepare  # noqa: E402

warnings.simplefilter("ignore")
pd.set_option("display.width", 220)

# Same pipeline as src.evaluate_tabular_mlp.fit, with the seed exposed (as in a10).
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

CAT = ["pickup", "delivery", "equipment"]


def fit(train: pd.DataFrame, columns: list[str], seed: int) -> object:
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    pre = ColumnTransformer([("num", numeric, columns),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    reg = make_pipeline(pre, TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=120, alpha=.003, batch_size=256,
                               random_state=seed), transformer=StandardScaler()))
    reg.fit(train, np.log(train.posted_rate / train.distance))
    return reg


with threadpool_limits(limits=2):
    rows, _ = prepare(pd.read_csv(f"{ROOT}/data/train_test.csv"))
    daily = rows.groupby("day").market_index.mean()
    rows["index_d1"] = (rows.day - pd.Timedelta(1, unit="D")).map(daily)
    rows["index_d1_missing"] = rows.index_d1.isna().astype(int)
    ok = rows[rows.eligible]
    no_trend = [c for c in NUM if c != "day_number"]
    arms = {"base": NUM, "base_no_trend": no_trend, "enriched": NUM + EXTRA, "enriched_no_trend": no_trend + EXTRA}
    out = []
    for cut in ("2025-03-31", "2025-04-30", "2025-05-31", "2025-06-30"):
        T = pd.Timestamp(cut)
        a, b = T + pd.offsets.MonthBegin(3), T + pd.offsets.MonthEnd(4)
        tr, te = ok[ok.day <= T], ok[(ok.day >= a) & (ok.day <= b)]
        for arm, cols in arms.items():
            for seed in (42, 0, 1):
                p = te.distance * np.exp(fit(tr, cols, seed).predict(te))
                m = evaluate(te, p)
                out.append({"train_end": cut, "test": f"{a:%m}-{b:%m}", "arm": arm, "seed": seed,
                            "score": m["score"], "bias_pct": 100 * m["bias"] / te.posted_rate.mean(),
                            "index_shift": te.index_d1.mean() - tr.index_d1.mean()})
    df = pd.DataFrame(out)
    piv = df.groupby(["train_end", "test", "arm"]).agg(score=("score", "mean"), score_sd=("score", "std"),
                                                       bias_pct=("bias_pct", "mean")).unstack("arm")
    print("mean of 3 seeds (42, 0, 1); score = 100*(1-WAPE); bias as % of mean test price")
    print(piv["score"].round(2).to_string())
    print("\nseed SD of score:")
    print(piv["score_sd"].round(2).to_string())
    print("\nbias %:")
    print(piv["bias_pct"].round(2).to_string())
    print("\nmean index_d1 shift test - train:", df.groupby("train_end").index_shift.first().round(3).to_dict())
