"""Run against an unmodified snapshot: python -I a01_verify.py SNAPSHOT OUTPUT_DIR."""
import hashlib
import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

root, out = map(Path, sys.argv[1:3])
root = root.resolve()
out.mkdir(parents=True, exist_ok=True)
os.chdir(root)
sys.path.insert(0, str(root))
from src.contracts import filter_training_labels, validate_serving_inputs
from src.data_quality import gate_replay_data
from src.manifest_utils import verify_manifest
from src.model import FreightRateModel


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    e = p-y
    return dict(n=len(y), score=100*(1-np.abs(e).sum()/y.sum()),
                within5=100*np.mean(np.abs(e)/y <= .05),
                mae=np.abs(e).mean(), rmse=np.sqrt(np.mean(e**2)), bias=e.mean(),
                max_ape_pct=100*np.max(np.abs(e)/y), outside5=int(np.sum(np.abs(e)/y > .05)))


def lookup(train, test):
    """Frozen hierarchical median log RPM. Same fallback order as existing ladder."""
    tr = train.assign(log_rpm=np.log(train.posted_rate/train.distance))
    pred = pd.Series(np.nan, index=test.index)
    for keys in (["equipment", "pickup", "delivery"], ["equipment", "pickup"], ["equipment"]):
        med = tr.groupby(keys).log_rpm.median().rename("m")
        match = test[keys].join(med, on=keys)["m"]
        pred = pred.fillna(match)
    return test.distance.to_numpy()*np.exp(pred.fillna(tr.log_rpm.median()).to_numpy())


df = pd.read_csv(root/"data/train_test.csv")
result = {"source_sha256": hashlib.sha256((root/"data/train_test.csv").read_bytes()).hexdigest(),
          "design": "Frozen models; no labels from scoring period added to history. Label-selected and raw scores reported separately.",
          "folds": {}}
predictions = []
for cutoff, start, end in [("2025-04-30","2025-05-01","2025-06-30"),
                           ("2025-06-30","2025-07-01","2025-08-31"),
                           ("2025-07-31","2025-08-01","2025-09-30"),
                           ("2025-08-31","2025-09-01","2025-10-31")]:
    train = df[df.date.le(cutoff)].copy()
    raw = df[df.date.between(start,end)].copy()
    clean = filter_training_labels(raw).clean_frame
    history = filter_training_labels(train).clean_frame
    model = FreightRateModel().fit(train)
    p_model, p_lookup = model.predict(raw), lookup(history,raw)
    eligible = raw.load_id.isin(clean.load_id).to_numpy()
    pairs = history.groupby(["equipment","pickup","delivery"]).size().rename("history_n")
    support = raw.join(pairs,on=["equipment","pickup","delivery"]).history_n.fillna(0)
    res = {"raw_n":len(raw), "eligible_n":int(eligible.sum()),
           "exact_cell_history_n_median":float(support.median()),
           "exact_cell_under5_pct":float(100*(support<5).mean()),
           "exact_cell_missing_pct":float(100*(support==0).mean())}
    for name,p in [("lookup",p_lookup),("production",p_model)]:
        res[name] = {"raw":metrics(raw.posted_rate,p), "label_selected":metrics(raw.posted_rate.to_numpy()[eligible],p[eligible])}
    result["folds"][cutoff]=res
    predictions.append(raw.assign(cutoff=cutoff,eligible=eligible,lookup=p_lookup,production=p_model,
                                  history_n=support.to_numpy())[["cutoff","load_id","date","equipment","posted_rate","eligible","lookup","production","history_n"]])

model = joblib.load(root/"models/freight_rate_model.joblib")
sample = pd.read_csv(root/"data/validation.csv").iloc[[0]].copy()
cases = {"future_2027":sample.assign(date="2027-01-01"),
         "empty_pickup":sample.assign(pickup=""),
         "null_pickup":sample.assign(pickup=None)}
result["direct_model_contract"]={}
for name, rows in cases.items():
    try:
        result["direct_model_contract"][name]=model.predict_with_details(rows,strict=True).to_dict("records")
    except Exception as exc:
        result["direct_model_contract"][name]={"error":str(exc)}

result["gate_mismatch"]={}
for name,change in [("zero_coordinates",dict(pickup_lat=0.,pickup_lon=0.)),
                    ("distance_6000",dict(distance=6000.)),
                    ("weight_500000",dict(weight=500000.))]:
    row=df.iloc[[0]].assign(**change)
    accepted, info=gate_replay_data(row)
    serve=validate_serving_inputs(row)
    result["gate_mismatch"][name]={"replay_accepted":len(accepted),"serving_accepted":int(serve.valid_mask.sum()),
                                    "serving_reasons":serve.reject_reasons}

manifest=json.loads((root/"models/freight_rate_model.manifest.json").read_text())
manifest["training_data"]["path"]="does-not-exist-for-review.csv"
probe=out/"missing_data_manifest.json"
probe.write_text(json.dumps(manifest))
try:
    verify_manifest(probe,check_data=True)
    result["missing_data_manifest_check"]="PASSED despite missing training data"
except SystemExit as exc:
    result["missing_data_manifest_check"]=str(exc)
pd.concat(predictions,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)
(out/"a01_results.json").write_text(json.dumps(result,indent=2,default=str))
print(json.dumps(result,indent=2,default=str))
