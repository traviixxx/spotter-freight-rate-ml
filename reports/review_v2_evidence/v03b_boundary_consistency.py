"""Is floor_usd always consistent with the MARGIN_PASS decision? Search the exact-95% boundary.

Scenario family Sales would naturally type: "usual cost C1 with 95%, spike C2 with 5%" in both
scenarios (or 90/10 vs 100/0 mixes), with q coming from a handful of resolved cases.
Usage: python -I v03b_boundary_consistency.py <export of v2 working tree>
"""
import itertools
import sys

sys.path.insert(0, sys.argv[1])
from src.market_quality import assess_quote  # noqa: E402

AS_OF = "2025-11-01T08:00:00Z"
base = dict(source="s", event_id="now", cohort="c", available_at="2025-11-01T07:00:00Z", as_of=AS_OF,
            expires_at="2025-11-02T07:00:00Z", half_life_days=30, min_margin=0.1)
found = []
total = 0
for n_cases, n_true in itertools.product(range(1, 13), range(0, 13)):
    if n_true > n_cases:
        continue
    outcomes = [dict(event_id=f"e{i}", cohort="c", reported_at=AS_OF, resolved_at=AS_OF, occurred=i < n_true) for i in range(n_cases)]
    for usual, event in (([[900, 0.95], [1050, 0.05]], [[900, 0.95], [1050, 0.05]]),
                         ([[900, 0.9], [1050, 0.1]], [[900, 1]]), ([[900, 1]], [[900, 0.9], [1050, 0.1]]),
                         ([[900, 0.97], [1050, 0.03]], [[900, 0.93], [1050, 0.07]])):
        for quote in (1000.00, 1166.67):
            r = assess_quote(1000, {**base, "usual_costs": usual, "event_costs": event, "quote_usd": quote}, outcomes, as_of=AS_OF)
            total += 1
            passed = r["decision"] == "MARGIN_PASS"
            if passed != (quote >= r["floor_usd"]):
                found.append((n_true, n_cases, usual, event, quote, r["event_probability"], r["margin_quality_pct"], r["floor_usd"], r["decision"]))
print(f"checked {total} combinations; decision inconsistent with floor_usd: {len(found)}")
for f in found[:6]:
    print(f"   {f[0]}/{f[1]} events occurred, usual={f[2]}, event={f[3]}, quote={f[4]}: q={f[5]:.6f} Quality={f[6]!r} floor={f[7]} -> {f[8]}")
