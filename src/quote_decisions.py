"""Combine historical reference prices and market evidence for a batch of Sales quotes."""
import numpy as np
import pandas as pd

from src.decision import PriceEnvelope
from src.historical_prices import COLUMNS, price_book
from src.market_quality import assess_quote, instant


def _assess_load(reference, load_date, report, outcomes, history_end, reference_flag):
    if not reference:
        return dict(p50_usd=None, quote_usd=None, reference_n=0,
                    decision="REVIEW", reason="NO_HISTORICAL_REFERENCE")

    service_date = pd.Timestamp(load_date).date()
    if service_date <= history_end:
        raise ValueError("A frozen reference requires a load after the history cutoff")
    as_of = report.get("as_of") if isinstance(report, dict) else None
    decision = assess_quote(reference["p50_usd"], report, outcomes,
                            as_of=as_of, envelope_ok=reference_flag == "OK")
    if report and decision["reason"] != "INVALID_MARKET_DATA":
        if not history_end < instant(as_of).date() <= service_date:
            decision.update(decision="REVIEW", reason="QUOTE_TIME_OUTSIDE_WINDOW",
                            margin_quality_pct=None, event_probability=None,
                            floor_usd=None, floor_multiplier=None)
    decision.update(reference)
    return decision


def sales_decisions(loads, clean_history, predictions, market=None):
    market = market or {}
    reports = market.get("quotes", {})
    outcomes = market.get("outcomes", [])
    unknown = set(reports) - set(loads.load_id)
    if unknown:
        raise ValueError(f"Market reports reference unknown load IDs: {sorted(unknown)[:5]}")
    if reports and loads.load_id.duplicated().any():
        raise ValueError("Market reports require unique load IDs")

    book = price_book(clean_history)
    references = [book.get(key, {}) for key in loads[COLUMNS].itertuples(index=False, name=None)]
    history_end = pd.to_datetime(clean_history["date"]).max().date()
    envelope = PriceEnvelope.for_loads(clean_history, loads)
    forecast_flags = envelope.flags(predictions.predicted_rate.round(2).to_numpy())
    reference_flags = envelope.flags([ref.get("p50_usd", np.nan) for ref in references])
    decisions = [
        _assess_load(ref, row.date, reports.get(row.load_id), outcomes, history_end, flag)
        for row, ref, flag in zip(loads.itertuples(), references, reference_flags)
    ]
    sales_flags = envelope.flags([d["quote_usd"] for d in decisions])
    for decision, reference_flag, sales_flag in zip(decisions, reference_flags, sales_flags):
        decision["p50_envelope_flag"] = reference_flag
        decision["quote_envelope_flag"] = sales_flag if decision["quote_usd"] is not None else "NO_QUOTE"
        if sales_flag != "OK" and decision["decision"] == "MARGIN_PASS":
            decision.update(decision="REVIEW", reason="ENVELOPE_REVIEW")

    details = pd.concat([predictions.reset_index(drop=True), forecast_flags.reset_index(drop=True),
                         pd.DataFrame(decisions)], axis=1)
    return details, forecast_flags.value_counts().to_dict()
