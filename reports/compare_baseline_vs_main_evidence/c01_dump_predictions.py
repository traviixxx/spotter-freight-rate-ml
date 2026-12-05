"""Dump per-row out-of-time predictions of one branch's model under a common protocol.

Usage: python -I c01_dump_predictions.py <snapshot> <kind: orig|refactor|refactor_hgb> <out.csv>

Protocol (identical for every model):
  * 4 expanding-window folds: train dates <= T, score the next two months
    (T = 2025-04-30, 06-30, 07-31, 08-31), as in both branches' train.py.
  * each model cleans its own training labels with its own rule;
  * test rows = loads in the window with 1.30 < posted_rate/distance < 3.80
    (the same 37,785 rows both branches report on);
  * spatial holdout: train <= 2025-08-31 without the 8 cities of f913a36's train.py,
    score Sep-Oct loads touching those cities;
  * validation.csv (Nov-Dec, no labels) is also predicted by the full-data model.
"""
from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd

SNAP, KIND, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, SNAP)
warnings.simplefilter("ignore")

if KIND == "orig":
    from src.model import HybridFreightRateModel as M

    def make():
        return M(model_type="hybrid")

    def pred(m, df):
        return np.asarray(m.predict(df), float)
else:
    from src.model import FreightRateModel as M

    def make():
        return M(include_hgb_residual=True) if KIND == "refactor_hgb" else M()

    def pred(m, df):
        return np.asarray(m.predict(df, strict=False), float)

df = pd.read_csv(f"{SNAP}/data/train_test.csv")
df["dt"] = pd.to_datetime(df["date"])
rpm = df.posted_rate / df.distance
band = (rpm > 1.30) & (rpm < 3.80)
FOLDS = [("F1", "2025-04-30", "2025-05-01", "2025-06-30"), ("F2", "2025-06-30", "2025-07-01", "2025-08-31"),
         ("F3", "2025-07-31", "2025-08-01", "2025-09-30"), ("F4", "2025-08-31", "2025-09-01", "2025-10-31")]
HELD = {"Baltimore", "Buffalo", "Dallas", "Fresno", "Madison", "New Orleans", "Phoenix", "Savannah"}

rows, fit_s = [], {}
for name, tr_end, a, b in FOLDS:
    tr = df[df.dt <= tr_end].drop(columns="dt")
    te = df[(df.dt >= a) & (df.dt <= b) & band]
    t0 = time.time()
    m = make().fit(tr)
    fit_s[name] = time.time() - t0
    rows.append(pd.DataFrame({"load_id": te.load_id, "split": name, "y": te.posted_rate, "pred": pred(m, te.drop(columns="dt"))}))

tr = df[(df.dt <= "2025-08-31") & ~df.pickup.isin(HELD) & ~df.delivery.isin(HELD)].drop(columns="dt")
te = df[(df.dt >= "2025-09-01") & band & (df.pickup.isin(HELD) | df.delivery.isin(HELD))]
m = make().fit(tr)
rows.append(pd.DataFrame({"load_id": te.load_id, "split": "ST_unseen", "y": te.posted_rate, "pred": pred(m, te.drop(columns="dt"))}))

out = pd.concat(rows)
out["model"] = KIND
out.to_csv(OUT, index=False)
print(KIND, {k: round(v, 1) for k, v in fit_s.items()}, "rows", len(out), "non-finite", int((~np.isfinite(out.pred)).sum()))
