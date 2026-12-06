"""Combine historical reference prices, model bands, and market evidence for a batch of Sales quotes."""
import numpy as np
import pandas as pd

from src.decision import PriceEnvelope
from src.historical_prices import COLUMNS, price_book
from src.market_quality import assess_quote, instant


def _model_band_flag(quote_usd, lo, hi) -> str:
    if quote_usd is None or not np.isfinite(quote_usd):
        return "NO_QUOTE"
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
        return "NO_MODEL_BAND"
    q = round(float(quote_usd), 2)
    lo_r = round(float(lo), 2)
    hi_r = round(float(hi), 2)
    if q < lo_r:
        return "BELOW_MODEL_BAND"
    if q > hi_r:
        return "ABOVE_MODEL_BAND"
    return "OK"


def _assess_load(
    reference,
    load_date,
    report,
    outcomes,
    history_end,
    model_status,
    band_lo,
    band_hi,
):
    ref_fields = (
        dict(reference)
        if reference
        else dict(p49_usd=None, p50_usd=None, p51_usd=None, reference_n=0, median_ids=None)
    )
    if model_status == "REJECTED":
        out = assess_quote(ref_fields["p50_usd"], None, outcomes, as_of=None)
        out.update(ref_fields, decision="REVIEW", reason="INPUT_CONTRACT_REJECTED")
        return out

    dt = pd.to_datetime(load_date, errors="coerce")
    if pd.isna(dt):
        out = assess_quote(ref_fields["p50_usd"], None, outcomes, as_of=None)
        out.update(ref_fields, decision="REVIEW", reason="INPUT_DATE_INVALID")
        return out

    service_date = dt.date()
    if service_date <= history_end:
        out = assess_quote(ref_fields["p50_usd"], None, outcomes, as_of=None)
        out.update(ref_fields, decision="REVIEW", reason="SERVICE_DATE_IN_HISTORY")
        return out

    as_of = report.get("as_of") if isinstance(report, dict) else None
    model_band = (
        (band_lo, band_hi)
        if (band_lo is not None and band_hi is not None and np.isfinite(band_lo) and np.isfinite(band_hi))
        else None
    )
    decision = assess_quote(
        ref_fields["p50_usd"],
        report,
        outcomes,
        as_of=as_of,
        envelope_ok=True,
        model_band=model_band,
    )
    if report and decision["reason"] != "INVALID_MARKET_DATA":
        if not history_end < instant(as_of).date() <= service_date:
            decision.update(
                decision="REVIEW",
                reason="QUOTE_TIME_OUTSIDE_WINDOW",
                margin_quality_pct=None,
                event_probability=None,
                floor_usd=None,
                floor_multiplier=None,
            )
    decision.update(ref_fields)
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

    statuses = (
        predictions["status"].tolist()
        if "status" in predictions.columns
        else ["OK"] * len(loads)
    )
    band_los = (
        predictions["band_lo_90"].to_numpy(dtype=float)
        if "band_lo_90" in predictions.columns
        else np.full(len(loads), np.nan)
    )
    band_his = (
        predictions["band_hi_90"].to_numpy(dtype=float)
        if "band_hi_90" in predictions.columns
        else np.full(len(loads), np.nan)
    )

    decisions = [
        _assess_load(
            ref,
            row.date,
            reports.get(row.load_id),
            outcomes,
            history_end,
            st,
            lo if np.isfinite(lo) else None,
            hi if np.isfinite(hi) else None,
        )
        for row, ref, st, lo, hi in zip(loads.itertuples(), references, statuses, band_los, band_his)
    ]
    sales_flags = envelope.flags([d["quote_usd"] if d["quote_usd"] is not None else np.nan for d in decisions])
    for decision, reference_flag, sales_flag, lo, hi in zip(
        decisions, reference_flags, sales_flags, band_los, band_his
    ):
        has_quote = decision["quote_usd"] is not None
        decision["p50_envelope_flag"] = reference_flag if decision["p50_usd"] is not None else "NO_REFERENCE"
        decision["quote_envelope_flag"] = sales_flag if has_quote else "NO_QUOTE"
        decision["quote_model_band_flag"] = _model_band_flag(decision["quote_usd"], lo, hi)
        if has_quote and sales_flag != "OK" and decision["reason"] in (
            "MARGIN_TARGET_MET",
            "BELOW_MARGIN_TARGET",
            "OUTSIDE_MODEL_BAND",
        ):
            decision.update(decision="REVIEW", reason="ENVELOPE_REVIEW")

    details = pd.concat(
        [
            predictions.reset_index(drop=True),
            forecast_flags.reset_index(drop=True),
            pd.DataFrame(decisions),
        ],
        axis=1,
    )
    return details, forecast_flags.value_counts().to_dict()
