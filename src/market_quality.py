"""Conditional gross-margin risk for a quote, using evidence available at decision time."""
from datetime import datetime
from decimal import Decimal, ROUND_CEILING
from math import isfinite

CENT = Decimal("0.01")
TARGET = Decimal("0.95")


def number(value):
    if isinstance(value, bool):
        raise ValueError("Expected a number")
    num = Decimal(str(value))
    if not num.is_finite():
        raise ValueError("Expected a finite number")
    return num


def instant(value):
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError("Timestamp requires a timezone")
    return timestamp


def case_probability(report, outcomes, as_of):
    """Beta(1,1) prior with time-decayed observations in the same source/scope/horizon."""
    successes = Decimal(1)
    total = Decimal(2)
    seen = set()
    half_life = float(report["half_life_days"])
    if not isfinite(half_life) or half_life <= 0:
        raise ValueError("Invalid half-life")
    for case in outcomes:
        if case["cohort"] != report["cohort"] or case["event_id"] == report["event_id"]:
            continue
        if case.get("occurred") is None or instant(case["resolved_at"]) > as_of:
            continue
        reported = instant(case["reported_at"])
        if reported > instant(case["resolved_at"]) or type(case["occurred"]) is not bool:
            raise ValueError("Invalid resolved observation")
        if case["event_id"] in seen:
            raise ValueError("Duplicate resolved event")
        seen.add(case["event_id"])
        age_days = (as_of - reported).total_seconds() / 86400
        weight = Decimal(str(2 ** (-age_days / half_life)))
        successes += weight * int(case["occurred"])
        total += weight
    return (successes / total if seen else None), len(seen)


def cost_distribution(points):
    """Finite conditional cost distribution, USD and probability pairs."""
    values = [(number(cost), number(mass)) for cost, mass in points]
    if any(cost < 0 or mass <= 0 for cost, mass in values) or sum(m for _, m in values) != 1:
        raise ValueError("Cost probabilities must be positive and sum to one")
    return values


def assess_quote(p50, report=None, outcomes=(), *, as_of, envelope_ok=True):
    """Evaluate a supplied net selling price. Null Quality always requires review."""
    base = number(p50)
    if base <= 0:
        raise ValueError("P50 must be positive")
    result = dict(p50_usd=float(base), quote_usd=None, event_id=None,
                  event_probability=None, resolved_events=0, market_as_of=as_of,
                  min_margin=None, market_source=None, market_cohort=None, margin_quality_pct=None,
                  floor_usd=None, floor_multiplier=None, decision="REVIEW", reason="NO_MARKET_REPORT")
    if not report:
        return result
    try:
        decision_time = instant(as_of)
        event_id = report["event_id"]
        if not all(isinstance(v, str) and v.strip() for v in (event_id, report["cohort"], report["source"])):
            raise ValueError("Missing event identity, source or cohort")
        if report.get("quote_usd") is None:
            return dict(result, reason="NO_QUOTE_PRICE")
        price = number(report["quote_usd"])
        margin = number(report["min_margin"])
        if price <= 0 or not 0 <= margin < 1:
            raise ValueError("Invalid price or margin")
        result.update(event_id=event_id, quote_usd=float(price), market_source=report["source"],
                      market_cohort=report["cohort"], min_margin=float(margin))
        if not instant(report["available_at"]) <= decision_time < instant(report["expires_at"]):
            return dict(result, reason="REPORT_OUTSIDE_VALIDITY")
        q, count = case_probability(report, outcomes, decision_time)
        result.update(resolved_events=count, event_probability=None if q is None else float(q))
        if q is None:
            return dict(result, reason="NO_RESOLVED_CASES")
        if not report.get("usual_costs") or not report.get("event_costs"):
            return dict(result, reason="COST_IMPACT_UNKNOWN")
        mixture = []
        for field, probability in (("usual_costs", 1-q), ("event_costs", q)):
            mixture.extend((cost, probability*mass) for cost, mass in cost_distribution(report[field]))
        permitted_cost = price*(1-margin)
        quality = sum((mass for cost, mass in mixture if cost <= permitted_cost), Decimal(0))
        cumulative = Decimal(0)
        for cost, mass in sorted(mixture):
            cumulative += mass
            if cumulative >= TARGET:
                floor = (cost/(1-margin)).quantize(CENT, rounding=ROUND_CEILING)
                break
        result.update(margin_quality_pct=float(100*quality), floor_usd=float(floor),
                      floor_multiplier=float(floor/base))
        if not envelope_ok:
            return dict(result, reason="ENVELOPE_REVIEW")
        if quality < TARGET:
            return dict(result, reason="BELOW_MARGIN_TARGET")
        return dict(result, decision="MARGIN_PASS", reason="MARGIN_TARGET_MET")
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError) as exc:
        return dict(result, reason="INVALID_MARKET_DATA", detail=str(exc))
