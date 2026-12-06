"""Conditional gross-margin risk for a quote, using evidence available at decision time."""
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from math import isfinite

CENT = Decimal("0.01")
# Sales reports describe the market and the costs. These fields set the approval rule,
# so a report that carries them is rejected instead of being allowed to choose its own rule.
POLICY_FIELDS = ("min_margin", "half_life_days", "target_quality", "min_evidence_weight")


@dataclass(frozen=True)
class MarginPolicy:
    """Approval rule owned by the system: required margin, evidence decay, pass threshold, and min evidence weight."""

    min_margin: Decimal
    half_life_days: float
    target_quality: Decimal
    min_evidence_weight: Decimal = Decimal("0.10")

    def __post_init__(self):
        if not 0 <= self.min_margin < 1:
            raise ValueError("Minimum margin must be in [0, 1)")
        if not isfinite(self.half_life_days) or self.half_life_days <= 0:
            raise ValueError("Half-life must be a positive number of days")
        if not 0 < self.target_quality <= 1:
            raise ValueError("Target quality must be in (0, 1]")
        if not self.min_evidence_weight.is_finite() or self.min_evidence_weight < 0:
            raise ValueError("Minimum evidence weight must be finite and non-negative")


DEFAULT_POLICY = MarginPolicy(
    min_margin=Decimal("0.10"),
    half_life_days=30.0,
    target_quality=Decimal("0.95"),
    min_evidence_weight=Decimal("0.10"),
)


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


def case_probability(report, outcomes, as_of, half_life_days, min_evidence_weight=Decimal("0.10")):
    """Beta(1,1) prior with time-decayed observations in the same source/scope/horizon.

    Returns (None, count) when no observations exist or when total decayed weight has
    fallen below `min_evidence_weight` (preventing ancient decayed cases from masquerading
    as verified current evidence).
    """
    successes = Decimal(1)
    total = Decimal(2)
    obs_weight = Decimal(0)
    seen = set()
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
        weight = Decimal(str(2 ** (-age_days / half_life_days)))
        obs_weight += weight
        successes += weight * int(case["occurred"])
        total += weight
    if not seen or obs_weight < min_evidence_weight:
        return None, len(seen)
    return successes / total, len(seen)


def cost_distribution(points):
    """Finite conditional cost distribution, USD and probability pairs."""
    values = [(number(cost), number(mass)) for cost, mass in points]
    if any(cost < 0 or mass <= 0 for cost, mass in values) or sum(m for _, m in values) != 1:
        raise ValueError("Cost probabilities must be positive and sum to one")
    return values


def _optional_positive_base(p50):
    if p50 is None or (isinstance(p50, float) and not isfinite(p50)):
        return None
    base = number(p50)
    if base <= 0:
        raise ValueError("P50 must be positive when supplied")
    return base


def _within_model_band(price: Decimal, model_band) -> bool:
    if model_band is None:
        return True
    lo_raw, hi_raw = model_band
    if lo_raw is None or hi_raw is None:
        return False
    if isinstance(lo_raw, float) and not isfinite(lo_raw):
        return False
    if isinstance(hi_raw, float) and not isfinite(hi_raw):
        return False
    lo = number(round(float(lo_raw), 2))
    hi = number(round(float(hi_raw), 2))
    return lo <= price <= hi


def assess_quote(
    p50=None,
    report=None,
    outcomes=(),
    *,
    as_of,
    envelope_ok=True,
    model_band=None,
    policy=DEFAULT_POLICY,
):
    """Evaluate a supplied net selling price. Null Quality always requires review.

    - `p50` is optional: loads on new lanes or expansion cities without historical P50
      still compute `margin_quality_pct` and `floor_usd` (`floor_multiplier` is None).
    - `policy` owns `min_margin`, `half_life_days`, `target_quality`, and `min_evidence_weight`.
      A Sales report attempting to set any policy field returns INVALID_MARKET_DATA.
    - When `model_band=(band_lo_90, band_hi_90)` is supplied, quotes outside the calibrated
      90% model interval route to REVIEW (`OUTSIDE_MODEL_BAND`).
    """
    base = _optional_positive_base(p50)
    default_reason = "NO_MARKET_REPORT" if base is not None else "NO_HISTORICAL_REFERENCE"
    result = dict(
        p50_usd=float(base) if base is not None else None,
        quote_usd=None,
        event_id=None,
        event_probability=None,
        resolved_events=0,
        market_as_of=as_of,
        min_margin=None,
        market_source=None,
        market_cohort=None,
        margin_quality_pct=None,
        floor_usd=None,
        floor_multiplier=None,
        decision="REVIEW",
        reason=default_reason,
    )
    if not report:
        return result
    try:
        decision_time = instant(as_of)
        event_id = report["event_id"]
        if not all(isinstance(v, str) and v.strip() for v in (event_id, report["cohort"], report["source"])):
            raise ValueError("Missing event identity, source or cohort")
        supplied_policy = sorted(set(POLICY_FIELDS) & set(report))
        if supplied_policy:
            raise ValueError(f"Policy fields are set by the system, not by the report: {supplied_policy}")
        if report.get("quote_usd") is None:
            return dict(result, reason="NO_QUOTE_PRICE")
        price = number(report["quote_usd"])
        margin = policy.min_margin
        if price <= 0:
            raise ValueError("Invalid price")
        result.update(
            event_id=event_id,
            quote_usd=float(price),
            market_source=report["source"],
            market_cohort=report["cohort"],
            min_margin=float(margin),
        )
        if not instant(report["available_at"]) <= decision_time < instant(report["expires_at"]):
            return dict(result, reason="REPORT_OUTSIDE_VALIDITY")
        q, count = case_probability(
            report, outcomes, decision_time, policy.half_life_days, policy.min_evidence_weight
        )
        result.update(resolved_events=count, event_probability=None if q is None else float(q))
        if q is None:
            return dict(result, reason="NO_RESOLVED_CASES")
        if not report.get("usual_costs") or not report.get("event_costs"):
            return dict(result, reason="COST_IMPACT_UNKNOWN")
        mixture = []
        for field, probability in (("usual_costs", 1 - q), ("event_costs", q)):
            mixture.extend((cost, probability * mass) for cost, mass in cost_distribution(report[field]))
        permitted_cost = price * (1 - margin)
        quality = sum((mass for cost, mass in mixture if cost <= permitted_cost), Decimal(0))
        cumulative = Decimal(0)
        for cost, mass in sorted(mixture):
            cumulative += mass
            if cumulative >= policy.target_quality:
                floor = (cost / (1 - margin)).quantize(CENT, rounding=ROUND_CEILING)
                break
        # Floor display to 0.01 percentage points so values < 95% never round up to 95.0%.
        quality_pct = float((100 * quality).quantize(CENT, rounding=ROUND_FLOOR))
        result.update(
            margin_quality_pct=quality_pct,
            floor_usd=float(floor),
            floor_multiplier=float(floor / base) if base is not None else None,
        )
        if not envelope_ok:
            return dict(result, reason="ENVELOPE_REVIEW")
        if quality < policy.target_quality:
            return dict(result, reason="BELOW_MARGIN_TARGET")
        if not _within_model_band(price, model_band):
            return dict(result, reason="OUTSIDE_MODEL_BAND")
        return dict(result, decision="MARGIN_PASS", reason="MARGIN_TARGET_MET")
    except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError) as exc:
        return dict(result, reason="INVALID_MARKET_DATA", detail=str(exc))
