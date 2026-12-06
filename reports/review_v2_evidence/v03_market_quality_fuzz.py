"""Fuzz src.market_quality.assess_quote against an independent exact (Fraction) implementation of the
formulas in reports/Sales_Market_Quality_Proposal.md, and check its invariants.

Usage: python -I v03_market_quality_fuzz.py <export of v2 working tree>
"""
import random
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from math import ceil

sys.path.insert(0, sys.argv[1])
from src.market_quality import assess_quote  # noqa: E402

random.seed(7)
T0 = datetime(2025, 11, 1, 8, tzinfo=timezone.utc)
iso = lambda t: t.isoformat().replace("+00:00", "Z")  # noqa: E731


def dist(k):
    cuts = sorted(random.sample(range(1, 100), k - 1))
    masses = [b - a for a, b in zip([0, *cuts], [*cuts, 100])]
    return [[random.randrange(300, 2000), m / 100] for m in masses]


def reference(price, report, outcomes, as_of):
    s, tot, n = Fraction(1), Fraction(2), 0
    for c in outcomes:
        if c["cohort"] != report["cohort"] or c["occurred"] is None:
            continue
        resolved = datetime.fromisoformat(c["resolved_at"].replace("Z", "+00:00"))
        if resolved > as_of:
            continue
        age = (as_of - datetime.fromisoformat(c["reported_at"].replace("Z", "+00:00"))).total_seconds() / 86400
        w = Fraction(Decimal(str(2 ** (-age / report["half_life_days"]))))  # same weight definition as the code
        s += w * int(c["occurred"]); tot += w; n += 1
    if not n:
        return None
    q = s / tot
    m = Fraction(str(report["min_margin"]))
    mix = [(Fraction(str(c)), (1 - q) * Fraction(str(p))) for c, p in report["usual_costs"]] + \
          [(Fraction(str(c)), q * Fraction(str(p))) for c, p in report["event_costs"]]
    quality = sum(p for c, p in mix if c <= Fraction(str(price)) * (1 - m))
    cum = Fraction(0)
    for c, p in sorted(mix):
        cum += p
        if cum >= Fraction(95, 100):
            floor = Fraction(ceil(c / (1 - m) * 100), 100)
            break
    return float(q), float(100 * quality), float(floor), quality >= Fraction(95, 100)


n = bad = unknown = 0
viol = {"quality(floor)<95": 0, "quality(floor-0.01)>=95": 0, "not monotone in price": 0}
for _ in range(20000):
    cohort = "c"
    outcomes = []
    for i in range(random.randrange(0, 8)):
        rep_t = T0 - timedelta(days=random.uniform(0, 120))
        res_t = rep_t + timedelta(days=random.uniform(0, 20))
        outcomes.append(dict(event_id=f"e{i}", cohort=random.choice([cohort, cohort, "other"]), reported_at=iso(rep_t),
                             resolved_at=iso(res_t), occurred=random.choice([True, False, None])))
    report = dict(source="s", event_id="now", cohort=cohort, available_at=iso(T0 - timedelta(hours=1)), as_of=iso(T0),
                  expires_at=iso(T0 + timedelta(days=1)), half_life_days=random.choice([1, 7, 30, 90]),
                  min_margin=random.choice([0, 0.05, 0.1, 0.15, 0.25]), quote_usd=random.randrange(300, 2500),
                  usual_costs=dist(random.randrange(1, 4)), event_costs=dist(random.randrange(1, 4)))
    got = assess_quote(1000, report, outcomes, as_of=report["as_of"])
    exp = reference(report["quote_usd"], report, outcomes, T0)
    n += 1
    if exp is None:
        unknown += 1
        if got["reason"] != "NO_RESOLVED_CASES" or got["margin_quality_pct"] is not None:
            bad += 1
        continue
    q, quality, floor, passes = exp
    ok = abs(got["event_probability"] - q) < 1e-12 and abs(got["margin_quality_pct"] - quality) < 1e-9 and got["floor_usd"] == floor \
        and (got["decision"] == "MARGIN_PASS") == passes
    bad += not ok
    if not ok and bad <= 5:
        print("MISMATCH", got, exp)
    at = lambda p: assess_quote(1000, {**report, "quote_usd": p}, outcomes, as_of=report["as_of"])["margin_quality_pct"]  # noqa: E731
    viol["quality(floor)<95"] += at(floor) < 95
    viol["quality(floor-0.01)>=95"] += at(round(floor - 0.01, 2)) >= 95
    viol["not monotone in price"] += at(report["quote_usd"] + 100) < got["margin_quality_pct"]
print(f"cases {n}: UNKNOWN (no resolved case) {unknown}; mismatches versus exact reference {bad}")
print("invariant violations:", viol)
