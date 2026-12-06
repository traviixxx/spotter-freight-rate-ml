"""s02: Empirical probes of v2/bid-ask-forecast (b6551c5) contracts, Sales margin gate, and replay parity."""
from __future__ import annotations

from decimal import Decimal
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python s02_decision_gate_and_contract_probes.py <snapshot_dir>")
    snap = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(snap))

    from src.contracts import filter_training_labels, validate_serving_inputs
    from src.data_quality import gate_replay_data
    from src.decision import PriceEnvelope
    from src.historical_prices import COLUMNS, price_book
    from src.market_quality import DEFAULT_POLICY, assess_quote
    from src.quote_decisions import sales_decisions

    train_raw = pd.read_csv(snap / "data/train_test.csv")
    val_df = pd.read_csv(snap / "data/validation.csv")
    manifest = json.loads((snap / "models/freight_rate_model.manifest.json").read_text())
    conformal_q = manifest["conformal_q_by_tier"]
    model = joblib.load(snap / "models/freight_rate_model.joblib")
    train_clean = filter_training_labels(train_raw).clean_frame

    print("=== PROBE 2A: NO_HISTORICAL_REFERENCE LOCKOUT IN CLI MARGIN QUALITY GATE ===")
    book = price_book(train_clean)
    has_ref = np.array([ (r.pickup, r.delivery, r.equipment) in book for r in val_df.itertuples() ])
    val_det = model.predict_with_details(val_df, strict=True, conformal_q_by_tier=conformal_q)
    tiers = val_det["confidence_tier"].to_numpy()

    print(f"Total validation loads: {len(val_df)}")
    print(f"Loads WITH historical P50:    {int(has_ref.sum())} ({100*has_ref.mean():.2f}%)")
    print(f"Loads WITHOUT historical P50: {int((~has_ref).sum())} ({100*(~has_ref).mean():.2f}%)")
    for t in sorted(set(tiers)):
        m = tiers == t
        print(f"  tier={t:16s}: total={int(m.sum()):5d} | missing_P50={int((m & ~has_ref).sum()):5d} ({100*(~has_ref[m]).mean():.2f}%)")

    # Supply valid, profitable Sales reports + resolved outcomes for ALL 12,000 loads
    quotes = {}
    for row, pred in zip(val_df.itertuples(), val_det["predicted_rate"].to_numpy()):
        # Quote +20% above predicted_rate with cost at 75%..85% of predicted_rate -> true Quality = 100%
        q_usd = round(float(pred) * 1.20, 2)
        c0 = round(float(pred) * 0.75, 2)
        c1 = round(float(pred) * 0.85, 2)
        quotes[str(row.load_id)] = {
            "source": "OpsDesk",
            "event_id": f"ev-{row.load_id}",
            "cohort": "ops|national|all|tightness|7d",
            "available_at": "2025-10-31T12:00:00Z",
            "as_of": f"{row.date}T08:00:00Z",
            "expires_at": f"{row.date}T20:00:00Z",
            "quote_usd": q_usd,
            "usual_costs": [[c0, 1.0]],
            "event_costs": [[c1, 1.0]],
        }
    outcomes = [
        {
            "event_id": f"hist-{k}",
            "cohort": "ops|national|all|tightness|7d",
            "reported_at": f"2025-10-{10+k:02d}T08:00:00Z",
            "resolved_at": f"2025-10-{15+k:02d}T08:00:00Z",
            "occurred": bool(k % 2 == 0),
        }
        for k in range(6)
    ]
    full_decisions, _ = sales_decisions(val_df, train_clean, val_det, {"quotes": quotes, "outcomes": outcomes})
    print("\nDecision reason counts when valid profitable Sales reports exist for ALL 12,000 loads:")
    for k, v in full_decisions["reason"].value_counts().items():
        print(f"  {k:28s}: {v:5d}")
    no_ref_rows = full_decisions.loc[~has_ref]
    print(f"On {len(no_ref_rows)} missing-P50 loads despite valid quote_usd & costs supplied:")
    print(f"  quote_usd non-null count:          {int(no_ref_rows['quote_usd'].notna().sum())}")
    print(f"  margin_quality_pct non-null count: {int(no_ref_rows['margin_quality_pct'].notna().sum())}")
    print(f"  floor_usd non-null count:          {int(no_ref_rows['floor_usd'].notna().sum())}")
    print(f"  quote_envelope_flag values:        {no_ref_rows['quote_envelope_flag'].value_counts().to_dict()}")

    print("\n=== PROBE 2B: REFERENCE_FLAG VS QUOTE_FLAG COUPLING IN quote_decisions.py ===")
    ref_flags_vc = full_decisions.loc[has_ref, "p50_envelope_flag"].value_counts().to_dict()
    print(f"Validation p50_envelope_flag on 10,133 seen-lane loads: {ref_flags_vc}")
    # Construct synthetic sparse history group (<30 rows in equipment|distance_bucket) or out-of-envelope P50
    tiny_hist = train_clean.iloc[:25].copy()
    tiny_load = val_df.loc[has_ref].iloc[[0]].copy()
    # Ensure lane exists in tiny_hist
    tiny_hist.loc[0, "pickup"] = tiny_load["pickup"].iloc[0]
    tiny_hist.loc[0, "delivery"] = tiny_load["delivery"].iloc[0]
    tiny_hist.loc[0, "equipment"] = tiny_load["equipment"].iloc[0]
    tiny_det = val_det.loc[has_ref].iloc[[0]].copy()
    lid = str(tiny_load["load_id"].iloc[0])
    d_tiny, _ = sales_decisions(tiny_load, tiny_hist, tiny_det, {"quotes": {lid: quotes[lid]}, "outcomes": outcomes})
    print(
        f"Sparse-bucket check (n_bucket<30): decision={d_tiny['decision'].iloc[0]}, "
        f"reason={d_tiny['reason'].iloc[0]}, p50_flag={d_tiny['p50_envelope_flag'].iloc[0]}"
    )

    print("\n=== PROBE 2C: LOWER-BOUND DATE GATE ASYMMETRY & BATCH CRASH IN sales_decisions ===")
    sample = val_df.iloc[[0]].copy()
    for test_date in ("2025-11-01", "2025-10-31", "2025-01-01", "2020-01-01", "2015-01-01", "2026-01-01"):
        det_d = model.predict_with_details(sample.assign(date=test_date), strict=False, enforce_horizon=True)
        print(
            f"  model.predict_with_details(date={test_date}, enforce_horizon=True): "
            f"status={det_d['status'].iloc[0]:10s} pred={det_d['predicted_rate'].iloc[0]!s:12s} "
            f"reasons={det_d['reject_reasons'].iloc[0]}"
        )

    # Test batch crash in sales_decisions when 1 row has date <= 2025-10-31
    seen_row = val_df.loc[has_ref].iloc[[0]].copy()
    unseen_row = val_df.loc[~has_ref].iloc[[0]].copy()
    batch_seen_bad = pd.concat([val_df.loc[has_ref].iloc[[1, 2]], seen_row.assign(date="2025-10-31")], ignore_index=True)
    det_seen_bad = model.predict_with_details(batch_seen_bad, strict=True, conformal_q_by_tier=conformal_q)
    try:
        sales_decisions(batch_seen_bad, train_clean, det_seen_bad)
        seen_crash = "NO_CRASH"
    except Exception as exc:
        seen_crash = f"{type(exc).__name__}: {exc}"

    batch_unseen_bad = pd.concat([val_df.loc[has_ref].iloc[[1, 2]], unseen_row.assign(date="2025-10-31")], ignore_index=True)
    det_unseen_bad = model.predict_with_details(batch_unseen_bad, strict=True, conformal_q_by_tier=conformal_q)
    try:
        d_unseen_bad, _ = sales_decisions(batch_unseen_bad, train_clean, det_unseen_bad)
        unseen_crash = f"NO_CRASH (row 2 reason={d_unseen_bad['reason'].iloc[2]})"
    except Exception as exc:
        unseen_crash = f"{type(exc).__name__}: {exc}"

    print(f"  sales_decisions 3-row batch with 1 seen-lane row at 2025-10-31:   {seen_crash}")
    print(f"  sales_decisions 3-row batch with 1 unseen-lane row at 2025-10-31: {unseen_crash}")

    print("\n=== PROBE 2D: ENVELOPE WIDTH VS MODEL BAND, SELF-DECLARED COSTS, DECAYED EVIDENCE & 95.0% ROUNDING ===")
    env = PriceEnvelope.for_loads(train_clean, val_df)
    lo_env = env.limits["min"].to_numpy() * 0.90 * env.distance
    hi_env = env.limits["max"].to_numpy() * 1.10 * env.distance
    pred_arr = val_det["predicted_rate"].to_numpy()
    band_lo = val_det["band_lo_90"].to_numpy()
    band_hi = val_det["band_hi_90"].to_numpy()

    print(
        f"TE-000001: predicted=${pred_arr[0]:.2f}, 90%_band=[${band_lo[0]:.2f}, ${band_hi[0]:.2f}], "
        f"p50=${book[(val_df.loc[0,'pickup'], val_df.loc[0,'delivery'], val_df.loc[0,'equipment'])]['p50_usd']:.2f}, "
        f"envelope_OK_range=[${lo_env[0]:.2f}, ${hi_env[0]:.2f}]"
    )
    rel_lo = (lo_env / pred_arr - 1.0) * 100.0
    rel_hi = (hi_env / pred_arr - 1.0) * 100.0
    print(
        f"Across 12,000 loads: PriceEnvelope allows quotes down to median {np.median(rel_lo):.1f}% "
        f"(p05={np.quantile(rel_lo, 0.05):.1f}%) and up to +{np.median(rel_hi):.1f}% "
        f"(p95=+{np.quantile(rel_hi, 0.95):.1f}%) vs predicted_rate!"
    )

    # Lowest quote_usd on TE-000001 that still gets MARGIN_PASS when Sales declares low costs
    low_quote = float(np.ceil(lo_env[0] * 100) / 100.0)
    low_cost = round(low_quote * 0.80, 2)
    rep_low = {
        "TE-000001": {
            "source": "Sales demo",
            "event_id": "ev-low",
            "cohort": "ops|national|all|tightness|7d",
            "available_at": "2025-11-01T07:00:00Z",
            "as_of": "2025-11-01T08:00:00Z",
            "expires_at": "2025-11-02T07:00:00Z",
            "quote_usd": low_quote,
            "usual_costs": [[low_cost, 1.0]],
            "event_costs": [[low_cost, 1.0]],
        }
    }
    d_low, _ = sales_decisions(val_df.iloc[[0]], train_clean, val_det.iloc[[0]], {"quotes": rep_low, "outcomes": outcomes})
    print(
        f"Lowest MARGIN_PASS quote on TE-000001 (model=${pred_arr[0]:.2f}, P50=$946.26): "
        f"quote_usd=${low_quote:.2f} ({(low_quote/pred_arr[0]-1)*100:+.1f}% vs model, {(low_quote/946.26-1)*100:+.1f}% vs P50) -> "
        f"decision={d_low['decision'].iloc[0]}, flag={d_low['quote_envelope_flag'].iloc[0]}"
    )

    # Decayed evidence check (1 outcome 365 days old, half_life=30d -> weight = 2^(-365/30) = 0.000217)
    stale_outcome = [
        {
            "event_id": "ancient-case",
            "cohort": "ops|national|all|tightness|7d",
            "reported_at": "2024-11-01T08:00:00Z",
            "resolved_at": "2024-11-05T08:00:00Z",
            "occurred": False,
        }
    ]
    res_stale = assess_quote(1000, rep_low["TE-000001"], stale_outcome, as_of="2025-11-01T08:00:00Z")
    print(
        f"Ancient 1-year-old single outcome (weight=2^(-365/30)=2.17e-4): "
        f"resolved_events={res_stale['resolved_events']}, q={res_stale['event_probability']:.8f} (prior=0.5), "
        f"decision={res_stale['decision']}"
    )

    # 95.0% display vs REVIEW boundary check
    rep_boundary = dict(rep_low["TE-000001"], quote_usd=1000, usual_costs=[[900, 0.95], [1050, 0.05]], event_costs=[[1050, 1.0]])
    ancient_10yr = [
        {
            "event_id": "ancient-10yr",
            "cohort": "ops|national|all|tightness|7d",
            "reported_at": "2000-01-01T08:00:00Z",
            "resolved_at": "2000-01-05T08:00:00Z",
            "occurred": False,
        }
    ]
    # Make usual_costs=1.0 pass, event_costs=0.0 pass, and q slightly > 0.05 (e.g. 1/(2 + w) where q = 0.05000000000000001? Wait: min q with Beta(1,1) and n false is 1/(2+n))
    # With 18 false cases of weight 1: q = 1/20 = 0.05 -> quality = 1 - q = 0.95. If those 18 cases are 1 second old, weight < 1 -> q > 0.05 -> quality = 0.9499999998 -> rounds to 95.00%!
    almost_18_false = [
        {
            "event_id": f"f-{i}",
            "cohort": "ops|national|all|tightness|7d",
            "reported_at": "2025-11-01T07:59:59Z",
            "resolved_at": "2025-11-01T08:00:00Z",
            "occurred": False,
        }
        for i in range(18)
    ]
    rep_95 = dict(rep_low["TE-000001"], quote_usd=1000, usual_costs=[[900, 1.0]], event_costs=[[1050, 1.0]])
    res_95 = assess_quote(1000, rep_95, almost_18_false, as_of="2025-11-01T08:00:00Z")
    print(
        f"Boundary 18 recent false cases (1s age): margin_quality_pct={res_95['margin_quality_pct']!r} "
        f"(formatted 1dp={res_95['margin_quality_pct']:.1f}%), decision={res_95['decision']}, reason={res_95['reason']}"
    )

    print("\n=== PROBE 2E: REPLAY GATE (data_quality.py) VS PRODUCTION GATES (contracts.py) ===")
    replay_acc, replay_rep = gate_replay_data(train_raw)
    replay_clean_ids = set(replay_acc.loc[replay_acc["eligible"], "load_id"])
    prod_clean_ids = set(train_clean["load_id"])
    only_replay = len(replay_clean_ids - prod_clean_ids)
    only_prod = len(prod_clean_ids - replay_clean_ids)
    print(
        f"train_test.csv label gate parity: replay_eligible={len(replay_clean_ids)}, "
        f"prod_6MAD_kept={len(prod_clean_ids)}, only_in_replay={only_replay}, only_in_prod={only_prod}, "
        f"total_disagreements={only_replay + only_prod}"
    )

    # Adversarial input rows accepted by replay gate but rejected by serving contract
    adv = train_raw.iloc[:4].copy().reset_index(drop=True)
    adv.loc[0, ["pickup_lat", "pickup_lon"]] = [0.0, 0.0]   # Null Island
    adv.loc[1, "distance"] = 6000.0                         # >5000 miles
    adv.loc[1, "posted_rate"] = 12000.0                     # RPM=2.0
    adv.loc[2, "weight"] = 500_000.0                        # 10x weight error
    adv.loc[3, "market_index"] = 10.5                       # 10x MI error
    rep_adv, _ = gate_replay_data(adv)
    srv_adv = validate_serving_inputs(adv, strict=False)
    print(
        f"4 adversarial rows ([0,0] coords, 6000mi, 500k lb, MI=10.5): "
        f"replay_accepted={len(rep_adv)}/4 (eligible={int(rep_adv['eligible'].sum())}/4) vs "
        f"serving_contract_valid={int(srv_adv.valid_mask.sum())}/4"
    )


if __name__ == "__main__":
    main()
