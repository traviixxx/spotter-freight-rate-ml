"""Probes on the v2 working tree: envelope refactor equivalence, status of the P1 findings of
Freight_Final_Review_15c385e.md, and what the margin gate does and does not check.

Usage: python -I v02_gate_and_p1_probes.py <export of v2 working tree> <old decision.py from 15c385e> <scratch dir>
Runs predict.py only inside the export/scratch; never touches the repository.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT, OLD_DECISION, SCRATCH = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")

from src.contracts import filter_training_labels  # noqa: E402
from src.data_quality import gate_replay_data  # noqa: E402
from src.decision import envelope_guardrail  # noqa: E402
from src.market_quality import assess_quote  # noqa: E402
from src.quote_decisions import sales_decisions  # noqa: E402

spec = importlib.util.spec_from_file_location("old_decision", OLD_DECISION)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

train = pd.read_csv(ROOT / "data/train_test.csv")
val = pd.read_csv(ROOT / "data/validation.csv")
clean = filter_training_labels(train).clean_frame
model = joblib.load(ROOT / "models/freight_rate_model.joblib")
preds = model.predict(val, strict=False)

print("=" * 100)
print("1. ENVELOPE REFACTOR: PriceEnvelope (v2) versus envelope_guardrail of 15c385e on the same inputs")
rng = np.random.default_rng(0)
cases = {"model predictions": preds, "predictions x U(0.5, 1.6)": preds * rng.uniform(0.5, 1.6, len(preds)),
         "with 200 NaN": np.where(rng.random(len(preds)) < 200 / len(preds), np.nan, preds * rng.uniform(0.7, 1.4, len(preds)))}
sub = val.sample(3000, random_state=1)
for name, p in cases.items():
    new_flags, new_counts = envelope_guardrail(clean, val, p)
    old_flags, _ = old.envelope_guardrail(clean, val, p)
    print(f"   {name:28s} identical flags: {bool((new_flags.values == old_flags.values).all())}  counts {dict(sorted(new_counts.items()))}")
f_new, _ = envelope_guardrail(clean, sub, preds[sub.index.to_numpy()])
f_old, _ = old.envelope_guardrail(clean, sub, preds[sub.index.to_numpy()])
print(f"   shuffled 3,000-row subset with non-contiguous index: identical {bool((f_new.values == f_old.values).all())}, index preserved {f_new.index.equals(sub.index)}")

print("\n" + "=" * 100)
print("2. P1 FINDINGS OF THE 15c385e REVIEW: re-tested on v2")


def run_predict(extra, tag):
    out = SCRATCH / tag
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "predict.py", "--output", str(out / "pred.csv"), "--decisions-out", str(out / "dec.csv"),
           "--summary-out", str(out / "sum.json"), "--december-output", str(out / "december.csv"), *extra]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    last = (r.stderr or r.stdout).strip().splitlines()[-1][:160] if (r.stderr or r.stdout).strip() else ""
    return r.returncode, last


alt = copy.deepcopy(model)
alt.smearing_ *= 2
SCRATCH.mkdir(parents=True, exist_ok=True)
joblib.dump(alt, SCRATCH / "alternate.joblib")
code, last = run_predict(["--model", str(SCRATCH / "alternate.joblib")], "alt_model")
print(f"   a. artifact swapped for one that doubles prices      -> exit {code}: {last}")
shutil.copy(ROOT / "data/train_test.csv", SCRATCH / "train_changed.csv")
with open(SCRATCH / "train_changed.csv", "a") as fh:
    fh.write("\n")
code, last = run_predict(["--train-data", str(SCRATCH / "train_changed.csv")], "alt_train")
print(f"   b. --train-data points at a modified file             -> exit {code}: {last}")
row = val.iloc[[0]].copy()
far = model.predict_with_details(row.assign(date="2027-01-01"), strict=False)
print(f"   c. model.predict for 2027-01-01 (manifest horizon ends 2025-12-31) -> status {far.status.iloc[0]}, price {far.predicted_rate.iloc[0]:.2f}  [still priced when the model is called directly]")
for label, value in (("empty string", ""), ("None", None)):
    r = model.predict_with_details(row.assign(pickup=value), strict=False)
    print(f"   d. pickup = {label:12s} -> status {r.status.iloc[0]}, price {r.predicted_rate.iloc[0]}")
probe = train.iloc[[0]].copy()
for label, change in (("coords (0,0)", dict(pickup_lat=0.0, pickup_lon=0.0)), ("distance 6,000 mi", dict(distance=6000.0)), ("weight 500,000 lb", dict(weight=500000.0))):
    _, rep = gate_replay_data(probe.assign(**change))
    serving = model.predict_with_details(probe.assign(**change).drop(columns=["posted_rate", "quote_signal"]), strict=False).status.iloc[0]
    print(f"   e. {label:18s} replay gate accepted={rep['inputAccepted']}  serving contract status={serving}")

print("\n" + "=" * 100)
print("3. WHAT THE MARGIN GATE CHECKS (assess_quote / sales_decisions)")
snap = json.loads((ROOT / "examples/sales_market.json").read_text())
base_report, outcomes = snap["quotes"]["TE-000001"], snap["outcomes"]
details = model.predict_with_details(val, strict=True, conformal_q_by_tier=json.loads((ROOT / "models/freight_rate_model.manifest.json").read_text())["conformal_q_by_tier"])
row0 = details.iloc[0]
print(f"   TE-000001: model {row0.predicted_rate:.2f} (90% band {row0.band_lo_90:.2f}-{row0.band_hi_90:.2f})")


def decide(**changes):
    rep = {**base_report, **changes}
    d, _ = sales_decisions(val, clean, details, {"quotes": {"TE-000001": rep}, "outcomes": outcomes})
    r = d.iloc[0]
    return f"decision={r.decision:11s} reason={r.reason:22s} q={r.event_probability} Quality={r.margin_quality_pct} floor={r.floor_usd} p50={r.p50_usd} quote_flag={r.quote_envelope_flag}"


print("   as shipped (quote 1000)                        ", decide())
print("   quote 1166.67                                   ", decide(quote_usd=1166.67))
print("   Sales sets min_margin=0, quote 1050             ", decide(min_margin=0, quote_usd=1050))
print("   Sales declares both cost scenarios = 500, q 700 ", decide(usual_costs=[[500, 1]], event_costs=[[500, 1]], quote_usd=700))
print("   half_life_days = 1   (same evidence)            ", decide(half_life_days=1))
print("   half_life_days = 3650 (same evidence)           ", decide(half_life_days=3650))
print("   quote 620 with costs 500 (model says 855)       ", decide(usual_costs=[[500, 1]], event_costs=[[500, 1]], quote_usd=620))
print("   thirds as probabilities [1/3 x3 rounded]        ", decide(usual_costs=[[800, 0.3333], [850, 0.3333], [900, 0.3334]]))
print("   probabilities 0.1+0.2+0.7                       ", decide(usual_costs=[[800, 0.1], [850, 0.2], [900, 0.7]]))
print("   no resolved outcomes in cohort                  ", decide(cohort="other cohort"))
bad = val.copy()
bad.loc[bad.index[5], "date"] = "2025-10-15"
try:
    sales_decisions(bad, clean, details, None)
    print("   one load dated inside the history window        -> accepted")
except ValueError as exc:
    print(f"   one load dated inside the history window        -> whole batch raises ValueError: {exc}")

print("\n" + "=" * 100)
print("4. BOUNDARY: a mixture that is exactly 95% under exact arithmetic, for different q")
for n_success in range(0, 6):
    cases = [dict(outcomes[0], event_id=f"e{i}", occurred=(i < n_success), reported_at=base_report["as_of"], resolved_at=base_report["as_of"]) for i in range(5)]
    rep = {**base_report, "usual_costs": [[900, 0.95], [1050, 0.05]], "event_costs": [[900, 0.95], [1050, 0.05]]}
    r = assess_quote(1000, rep, cases, as_of=rep["as_of"])
    print(f"   {n_success}/5 resolved events occurred: q={r['event_probability']:.6f} Quality={r['margin_quality_pct']!r} -> {r['decision']} ({r['reason']})")
