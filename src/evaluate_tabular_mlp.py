"""Build the load-level table, gate each period, then compare MLPs on held-out prices."""
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.data_quality import gate_replay_data
from src.contracts import haversine_miles

ROOT = Path(__file__).resolve().parents[1]
CAT = ["pickup", "delivery", "equipment"]
NUM = ["log_distance", "weight_lb", "weight_missing", "weight_repaired", "pickup_lat", "pickup_lon",
       "delivery_lat", "delivery_lon", "air_miles", "day_number", "week_sin", "week_cos", "quarter_ramp"]
EXTRA = ["index_d1", "index_d1_missing"]
LIMITS = {"input_acceptance": .99, "eligible_label_coverage": .95, "weight_present": .95,
          "market_present": .95, "index_d1_coverage": .95}


def prepare(source):
    rows, gate = gate_replay_data(source)
    rows["log_distance"] = np.log(rows.distance)
    rows["weight_lb"] = rows.weight.abs()
    rows["weight_missing"] = rows.weight_lb.isna().astype(int)
    rows["weight_repaired"] = rows.weight.lt(0).astype(int)
    rows["air_miles"] = haversine_miles(rows.pickup_lat, rows.pickup_lon, rows.delivery_lat, rows.delivery_lon)
    rows["day_number"] = (rows.day - pd.Timestamp("2025-01-01")).dt.days
    angle = 2 * np.pi * rows.day.dt.weekday / 7
    rows["week_sin"], rows["week_cos"] = np.sin(angle), np.cos(angle)
    rows["quarter_ramp"] = rows.day.dt.month.mod(3).eq(0) * (rows.day.dt.day - 1) / (rows.day.dt.days_in_month - 1)
    rows["split"] = np.where(rows.date <= "2025-06-30", "train", np.where(rows.date <= "2025-08-31", "validation", "test"))
    return rows, gate


def fit(train, columns, width):
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    preprocess = ColumnTransformer([("num", numeric, columns),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
    regressor = make_pipeline(preprocess, TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=width, max_iter=120, alpha=.003,
                              batch_size=256, random_state=42), transformer=StandardScaler()))
    regressor.fit(train, np.log(train.posted_rate / train.distance))
    return regressor


def evaluate(rows, prices):
    error = prices - rows.posted_rate
    if rows.empty or not np.isfinite(prices).all():
        raise ValueError("Evaluation requires a nonempty cohort with finite prices")
    return {"within_5pct": (error.abs()/rows.posted_rate <= .05).mean(), "n": len(rows), "score": 100 * max(0, 1 - error.abs().sum() / rows.posted_rate.sum()),
            "mae": error.abs().mean(), "bias": error.mean(), "rmse": np.sqrt((error**2).mean())}


def main():
    path = ROOT / "data/train_test.csv"
    source = pd.read_csv(path)
    rows, gate = prepare(source)
    report = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "raw_shape": list(source.shape),
              "gate": gate, "thresholds": LIMITS, "periods": {}, "experiments": {}}
    raw_day = pd.to_datetime(source.date, errors="coerce")
    if raw_day.isna().any():
        raise ValueError("Undated source rows require reconciliation before temporal evaluation")
    for split, period in rows.groupby("split"):
        start, stop = {"train": ("2025-01-01","2025-06-30"), "validation": ("2025-07-01","2025-08-31"),
                       "test": ("2025-09-01","2025-10-31")}[split]
        received = int(raw_day.between(start, stop).sum())
        kpis = {"input_acceptance": len(period)/received, "eligible_label_coverage": period.eligible.sum()/received,
                "weight_present": period.weight.notna().mean(), "market_present": period.market_index.notna().mean()}
        report["periods"][split] = {"received": received, "eligible": int(period.eligible.sum()), "kpi": kpis,
            "days": period.day.nunique(), "cities": len(set(period.pickup) | set(period.delivery)),
            "directed_lanes": len(period[CAT[:2]].drop_duplicates()), "equipment": period.equipment.nunique()}
        if any(value < LIMITS[k] for k, value in kpis.items()):
            raise ValueError(f"KPI gate failed for {split}: {kpis}")
    daily = rows.groupby("day").market_index.mean()
    rows["snapshot_day"] = rows.day - pd.Timedelta(1, unit="D")
    rows["index_d1"] = rows.snapshot_day.map(daily)
    rows["index_d1_missing"] = rows.index_d1.isna().astype(int)
    for split, period in rows.groupby("split"):
        coverage = period.index_d1.notna().mean()
        report["periods"][split]["kpi"]["index_d1_coverage"] = coverage
        if coverage < LIMITS["index_d1_coverage"]:
            raise ValueError(f"Insufficient D-1 snapshot coverage in {split}")
    sets = {k:v.copy() for k,v in rows[rows.eligible].groupby("split")}
    test = sets["test"]
    for arm, columns in [("base", NUM), ("enriched", NUM + EXTRA)]:
        candidates = []
        valid = sets["validation"]
        for width in [(32,16), (64,32)]:
            model = fit(sets["train"], columns, width)
            val = evaluate(valid, valid.distance * np.exp(model.predict(valid)))
            candidates.append((val["score"], model, width, val))
        _, model, width, _ = max(candidates, key=lambda item: item[0])
        all_test = rows[rows.split.eq("test")]
        prices = all_test.distance * np.exp(model.predict(all_test))
        rows.loc[all_test.index, f"pred_{arm}"] = prices
        scores = prices.loc[test.index]
        report["experiments"][arm] = {"selected": width, "validation": {str(w): v for _,_,w,v in candidates},
                                     "test": evaluate(test, scores),
                                     "all_recorded_labels": evaluate(all_test, prices),
                                     "equipment": {k:evaluate(g, scores.loc[g.index]) for k,g in test.groupby("equipment")}}
        if arm == "enriched":
            joblib.dump({"pipeline": model, "features": columns + CAT,
                         "price_formula": "distance * exp(pipeline.predict(table))",
                         "dataset_sha256": report["sha256"], "train_end": "2025-06-30",
                         "validation_end": "2025-08-31", "hidden_layer_sizes": width},
                        ROOT / "models/mlp_d1_challenger.joblib", compress=3)
            constant = test.assign(index_d1=sets["train"].index_d1.median())
            report["frozen_constant_index"] = evaluate(test, test.distance * np.exp(model.predict(constant)))
            outage = test.assign(index_d1=np.nan, index_d1_missing=1)
            report["frozen_model_outage"] = evaluate(test, test.distance * np.exp(model.predict(outage)))
    cols = ["load_id","date","split","snapshot_day","eligible","distance",*CAT,*NUM,*EXTRA,"posted_rate","pred_base","pred_enriched"]
    rows[cols].to_csv(ROOT/"reports/ml_load_table.csv.gz",index=False,compression="gzip")
    report["table_shape"] = [len(rows),len(cols)]
    report["features"] = {"numeric": NUM, "categorical": CAT, "enrichment": EXTRA}
    (ROOT/"reports/ml_data_kpis.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report["experiments"], indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
