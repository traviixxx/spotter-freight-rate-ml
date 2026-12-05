"""(1) Does removing the collinear hav terms from the linear stage fix the Allentown<->New York quotes?
(2) Sensitivity of out-of-time error to the hard-coded lane shrinkage and ridge alpha."""
from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd

SNAP = sys.argv[1]
sys.path.insert(0, SNAP)

import src.model as M  # noqa: E402
from src.features import FreightFeatureProcessor  # noqa: E402
from src.model import HybridFreightRateModel  # noqa: E402

warnings.simplefilter("ignore")
pd.set_option("display.width", 220)

df = pd.read_csv(f"{SNAP}/data/train_test.csv")
df["dt"] = pd.to_datetime(df["date"])
va = pd.read_csv(f"{SNAP}/data/validation.csv")
committed = pd.read_csv(f"{SNAP}/validation_predictions.csv").set_index("load_id")["predicted_rate"]
RPM = df["posted_rate"] / df["distance"]
df["clean"] = (RPM > 1.30) & (RPM < 3.80)
FOLDS = [("F1", "2025-04-30", "2025-05-01", "2025-06-30"), ("F2", "2025-06-30", "2025-07-01", "2025-08-31"), ("F3", "2025-07-31", "2025-08-01", "2025-09-30"), ("F4", "2025-08-31", "2025-09-01", "2025-10-31")]
N_SPLINE = 8


class NoHavFP(FreightFeatureProcessor):
    def build_structural_matrix(self, proc: pd.DataFrame) -> np.ndarray:
        X = super().build_structural_matrix(proc)
        keep = np.ones(X.shape[1], dtype=bool)
        keep[[N_SPLINE + 2, N_SPLINE + 3]] = False
        return X[:, keep]


print("=" * 100)
print("1. FULL-DATA REFIT WITHOUT hav / log(hav) IN THE LINEAR STAGE (trees still see hav & circuity)")
M.FreightFeatureProcessor = NoHavFP
t0 = time.time()
m = HybridFreightRateModel(model_type="hybrid").fit(df)
p = pd.Series(m.predict(va), index=va["load_id"])
M.FreightFeatureProcessor = FreightFeatureProcessor
print(f"fit+predict {time.time() - t0:.0f}s")
odd_ids = ["TE-002908", "TE-006059", "TE-006506"]
print("Allentown<->New York quotes: committed", committed.loc[odd_ids].round(2).tolist(), "-> without hav terms", p.loc[odd_ids].round(2).tolist(), "| RPM", (p.loc[odd_ids].values / 70).round(3).tolist())
no_ids = va.loc[((va.pickup == "New Orleans") & (va.delivery == "Shreveport")) | ((va.pickup == "Shreveport") & (va.delivery == "New Orleans")), "load_id"].tolist()
print("New Orleans<->Shreveport (seen lane, hav 7mi): committed", committed.loc[no_ids].round(0).tolist(), "-> without hav terms", p.loc[no_ids].round(0).tolist())
rel = (p / committed.loc[p.index] - 1) * 100
rest = rel.drop(odd_ids)
print(f"all other 11,997 quotes: mean change={rest.mean():+.3f}% mean |change|={rest.abs().mean():.3f}% p99 |change|={rest.abs().quantile(.99):.3f}% max |change|={rest.abs().max():.3f}%")
big = rest[rest.abs() > 1.5]
print(f"quotes moving by more than 1.5%: {len(big)}")
if len(big):
    print(va.set_index("load_id").loc[big.index, ["pickup", "delivery", "distance", "equipment"]].assign(change_pct=big.round(2)).head(12).to_string())

print("\n" + "=" * 100)
print("2. SENSITIVITY TO THE HARD-CODED LANE SHRINKAGE (structural model, 4 temporal folds)")


def run(kwargs: dict) -> tuple[float, float, list[float]]:
    rm, mp = [], []
    for _, tr_end, a, b in FOLDS:
        f_tr = df[df.dt <= tr_end]
        f_te = df[(df.dt >= a) & (df.dt <= b) & df.clean]
        pr = HybridFreightRateModel(**kwargs).fit(f_tr).predict(f_te)
        y = f_te.posted_rate.values
        rm.append(float(np.sqrt(np.mean((y - pr) ** 2)))); mp.append(float(np.mean(np.abs(pr / y - 1)) * 100))
    return float(np.mean(rm)), float(np.mean(mp)), rm


for k in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0, 60.0):
    r, mpe, per = run(dict(model_type="ridge", lane_shrinkage=k))
    print(f"   ridge+TPS+laneEB  lane_shrinkage={k:5.1f}: mean RMSE=${r:.2f}  MAPE={mpe:.4f}%  folds={np.round(per, 2)}")
for a_ in (0.01, 0.1, 1.0, 10.0, 100.0):
    r, mpe, per = run(dict(model_type="ridge", ridge_alpha=a_))
    print(f"   ridge+TPS+laneEB  ridge_alpha={a_:6.2f}: mean RMSE=${r:.2f}  MAPE={mpe:.4f}%  folds={np.round(per, 2)}")
for s_ in (0.0, 0.005, 0.05, 0.5):
    r, mpe, per = run(dict(model_type="ridge", tps_smoothing=s_))
    print(f"   ridge+TPS+laneEB  tps_smoothing={s_:5.3f}: mean RMSE=${r:.2f}  MAPE={mpe:.4f}%  (temporal folds contain no unseen city, so this cannot move)")
t0 = time.time()
for k in (2.0, 3.0):
    r, mpe, per = run(dict(model_type="hybrid", lane_shrinkage=k))
    print(f"   HYBRID            lane_shrinkage={k:5.1f}: mean RMSE=${r:.2f}  MAPE={mpe:.4f}%  folds={np.round(per, 2)}  ({time.time() - t0:.0f}s)")
