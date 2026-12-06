"""Automated invariant tests for the Spotter AI Freight Rate Model.

Adapted from forecast-mlops/assets/test_invariants_template.py with extended
serving-contract refusal checks, batch-fault isolation, and decomposition parity.
Run via `pytest tests/test_invariants.py` or `python tests/test_invariants.py`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_MODEL_CACHE = None


def _get_model():
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = joblib.load(REPO_ROOT / "models" / "freight_rate_model.joblib")
    return _MODEL_CACHE


def predict(frame: pd.DataFrame, **kwargs) -> np.ndarray:
    return _get_model().predict(frame, strict=True, **kwargs)


def sample_rows() -> pd.DataFrame:
    df = pd.read_csv(REPO_ROOT / "data" / "validation.csv")
    # Pick diverse valid rows including standard, unseen city, and short-haul NY->Allentown
    nya = df[(df["pickup"] == "New York") & (df["delivery"] == "Allentown")].head(1)
    chi = df[(df["pickup"] == "Chicago") | (df["delivery"] == "Chicago")].head(2)
    base = df[df["equipment"] == "Dry Van"].head(3)
    return pd.concat([base, chi, nya], ignore_index=True)


DATE_COL = "date"
SIZE_COL = "distance"
CATEGORY_COL = "equipment"
RATIO_BOUNDS = (1.3, 3.8)
BOUNDARIES = [("2025-12-31", "2026-01-01"), ("2025-03-31", "2025-04-01")]
MAX_BOUNDARY_JUMP = 0.035
MALFORMED = {
    SIZE_COL: 0.0,
    CATEGORY_COL: "Unknown Category",
    "weight": 500_000.0,        # 10x unit error
    "market_index": 10.5,       # 10x unit error
    "pickup_lat": 0.0,          # invalid (0, lon) coordinate
    DATE_COL: "not-a-date",
    "pickup": "",               # blank origin with valid coordinates
    "delivery": None,           # missing destination with valid coordinates
}
BEYOND_HORIZON_DATE = "2027-01-01"
BEFORE_HORIZON_DATE = "2025-10-31"
ANCIENT_DATE = "2015-01-01"
LAST_VALIDATED_DATE = "2025-12-31"


def _refused(frame: pd.DataFrame) -> bool:
    try:
        out = predict(frame)
    except ValueError:
        return True
    return bool(np.isnan(np.asarray(out, float)).all())


def test_prices_finite_positive_and_plausible() -> None:
    rows = sample_rows()
    p = np.asarray(predict(rows), float)
    assert np.isfinite(p).all() and (p > 0).all()
    ratio = p / rows[SIZE_COL].to_numpy()
    lo, hi = RATIO_BOUNDS
    assert ((ratio > lo) & (ratio < hi)).all(), f"price/size outside {RATIO_BOUNDS}: {ratio}"


def test_continuous_across_cycle_boundaries() -> None:
    # Dry Van fixed lane row across Dec 31 -> Jan 1 and Mar 31 -> Apr 1
    row = pd.DataFrame(
        [
            {
                "pickup": "Lexington",
                "delivery": "Fort Wayne",
                "pickup_lat": 36.99152,
                "pickup_lon": -84.99876,
                "delivery_lat": 41.31561,
                "delivery_lon": -85.36206,
                "distance": 360.0,
                "equipment": "Dry Van",
                "weight": 32_000.0,
                "date": "2025-12-31",
                "market_index": 1.0,
            }
        ]
    )
    # 2026-01-01 is one day past the validated horizon. This test checks the shape of the
    # calendar terms, so it opts out of the serving horizon gate explicitly.
    for before, after in BOUNDARIES:
        a = float(predict(row.assign(**{DATE_COL: before}), enforce_horizon=False)[0])
        b = float(predict(row.assign(**{DATE_COL: after}), enforce_horizon=False)[0])
        jump = abs(b / a - 1.0)
        assert jump <= MAX_BOUNDARY_JUMP, f"{before}->{after}: {a:.2f} -> {b:.2f} ({b / a - 1:+.2%})"


def test_malformed_inputs_are_refused() -> None:
    row = sample_rows().iloc[[0]]
    priced = {}
    for col, bad in MALFORMED.items():
        if not _refused(row.assign(**{col: bad})):
            priced[col] = float(np.asarray(predict(row.assign(**{col: bad})), float)[0])
    # Also check explicit (0, 0) coordinate pair
    if not _refused(row.assign(pickup_lat=0.0, pickup_lon=0.0)):
        priced["coords_0_0"] = float(predict(row.assign(pickup_lat=0.0, pickup_lon=0.0))[0])
    if not _refused(row.assign(pickup="   ")):
        priced["pickup_whitespace"] = float(predict(row.assign(pickup="   "))[0])
    assert not priced, f"malformed inputs were priced: {priced}"


def test_dates_beyond_validated_horizon_are_refused() -> None:
    """A direct model call must refuse dates outside (cutoff, valid_until]."""
    row = sample_rows().iloc[[0]]
    assert _refused(row.assign(**{DATE_COL: BEYOND_HORIZON_DATE}))
    assert _refused(row.assign(**{DATE_COL: BEFORE_HORIZON_DATE}))
    assert _refused(row.assign(**{DATE_COL: ANCIENT_DATE}))
    rows = pd.concat(
        [
            row.assign(**{DATE_COL: LAST_VALIDATED_DATE}),
            row.assign(**{DATE_COL: BEYOND_HORIZON_DATE}),
            row.assign(**{DATE_COL: BEFORE_HORIZON_DATE}),
        ],
        ignore_index=True,
    )
    det = _get_model().predict_with_details(rows, strict=False)
    assert det.loc[0, "status"] != "REJECTED" and np.isfinite(det.loc[0, "predicted_rate"])
    assert det.loc[1, "status"] == "REJECTED" and np.isnan(det.loc[1, "predicted_rate"])
    assert "INPUT_DATE_BEYOND_HORIZON" in det.loc[1, "reject_reasons"]
    assert det.loc[2, "status"] == "REJECTED" and np.isnan(det.loc[2, "predicted_rate"])
    assert "INPUT_DATE_BEFORE_HORIZON" in det.loc[2, "reject_reasons"]
    research = predict(row.assign(**{DATE_COL: BEYOND_HORIZON_DATE}), enforce_horizon=False)
    past_research = predict(row.assign(**{DATE_COL: BEFORE_HORIZON_DATE}), enforce_horizon=False)
    assert np.isfinite(research).all() and np.isfinite(past_research).all()


def test_replay_gate_input_parity_with_serving_contract() -> None:
    """Replay gate must enforce the same physical and coordinate bounds as serving."""
    from src.data_quality import gate_replay_data

    base = pd.read_csv(REPO_ROOT / "data" / "train_test.csv", nrows=4).copy()
    base.loc[0, ["pickup_lat", "pickup_lon"]] = [0.0, 0.0]
    base.loc[1, "distance"] = 6_000.0
    base.loc[2, "weight"] = 500_000.0
    base.loc[3, "market_index"] = 10.5
    accepted, rep = gate_replay_data(base)
    assert len(accepted) == 0 and rep["inputQuarantined"] == 4


def test_batch_fault_isolation() -> None:
    """One malformed row must return NaN + REJECTED without crashing valid peer rows."""
    rows = sample_rows().iloc[:3].copy()
    rows.loc[1, "distance"] = 0.0
    det = _get_model().predict_with_details(rows, strict=False)
    assert det.loc[0, "status"] in ("OK", "OK_WITH_FLAGS") and np.isfinite(det.loc[0, "predicted_rate"])
    assert det.loc[1, "status"] == "REJECTED" and np.isnan(det.loc[1, "predicted_rate"])
    assert "INPUT_DISTANCE_INVALID" in det.loc[1, "reject_reasons"]
    assert det.loc[2, "status"] in ("OK", "OK_WITH_FLAGS") and np.isfinite(det.loc[2, "predicted_rate"])


def test_same_row_same_price_regardless_of_batch() -> None:
    rows = sample_rows()
    batch = np.asarray(predict(rows), float)
    single = np.array([predict(rows.iloc[[i]])[0] for i in range(len(rows))], float)
    assert np.allclose(batch, single, rtol=1e-12), f"max relative gap {np.max(np.abs(single / batch - 1)):.6%}"


def test_deterministic_repeat_call() -> None:
    rows = sample_rows()
    assert np.array_equal(np.asarray(predict(rows)), np.asarray(predict(rows)))


def test_multiplicative_decomposition_reconstructs_prediction() -> None:
    rows = sample_rows()
    det = _get_model().predict_with_details(rows, strict=True)
    fcols = [c for c in det.columns if c.startswith("factor_")]
    reconstructed = det[fcols].prod(axis=1).to_numpy(dtype=float)
    assert np.allclose(reconstructed, det["predicted_rate"].to_numpy(dtype=float), rtol=1e-9)


def run_all() -> dict[str, str]:
    results = {}
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                results[name] = "PASS"
            except Exception as exc:
                results[name] = f"FAIL: {exc}"
    return results


if __name__ == "__main__":
    res = run_all()
    failed = 0
    for k, v in res.items():
        print(f"{k:58s} {v}")
        if not v.startswith("PASS"):
            failed += 1
    raise SystemExit(1 if failed else 0)
