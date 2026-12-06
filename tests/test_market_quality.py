"""Sales quote policy regression cases. Run with python -m unittest discover -s tests."""
from decimal import Decimal
import json
from pathlib import Path
import unittest

from src.market_quality import MarginPolicy, assess_quote


class MarketQualityTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        snapshot = json.loads((root / "examples/sales_market.json").read_text())
        self.report = snapshot["quotes"]["TE-000001"]
        self.cases = snapshot["outcomes"]

    def decision(self, **kwargs):
        return assess_quote(1000, self.report, self.cases, as_of=self.report["as_of"], **kwargs)

    def test_price_floor_at_cent_boundary(self):
        self.assertEqual(self.decision()["margin_quality_pct"], 60)
        self.assertEqual(self.decision()["floor_usd"], 1166.67)
        self.report["quote_usd"] = 1166.66
        self.assertEqual(self.decision()["decision"], "REVIEW")
        self.report["quote_usd"] = 1166.67
        self.assertEqual(self.decision()["decision"], "MARGIN_PASS")
        self.assertEqual(self.decision(envelope_ok=False)["reason"], "ENVELOPE_REVIEW")

    def test_missing_quote_keeps_reference_out_of_margin_decision(self):
        self.report.pop("quote_usd")
        decision = self.decision()
        self.assertEqual(decision["reason"], "NO_QUOTE_PRICE")
        for result in (decision, assess_quote(1000, as_of=self.report["as_of"])):
            self.assertIsNone(result["quote_usd"])
            self.assertIsNone(result["margin_quality_pct"])
            self.assertEqual(result["decision"], "REVIEW")

    def test_ignore_unavailable_results_and_expired_report(self):
        self.cases[0]["resolved_at"] = "2025-11-02T09:00:00Z"
        self.assertIsNone(self.decision()["margin_quality_pct"])
        self.report["as_of"] = self.report["expires_at"]
        self.assertEqual(self.decision()["reason"], "REPORT_OUTSIDE_VALIDITY")

    def test_new_event_outcome_updates_quality(self):
        self.cases.append(dict(self.cases[0], event_id="independent-case", occurred=True))
        self.assertEqual(self.decision()["event_probability"], 0.5)
        self.assertEqual(self.decision()["margin_quality_pct"], 50)

    def test_exactly_95_percent_passes(self):
        self.report["usual_costs"] = self.report["event_costs"] = [[900, 0.95], [1050, 0.05]]
        self.assertEqual(self.decision()["margin_quality_pct"], 95)
        self.assertEqual(self.decision()["floor_usd"], 1000)
        self.assertEqual(self.decision()["decision"], "MARGIN_PASS")

    def test_policy_fields_in_sales_report_are_rejected(self):
        self.report["quote_usd"] = 1050
        for field, value in (("min_margin", 0), ("half_life_days", 1)):
            decision = assess_quote(1000, dict(self.report, **{field: value}), self.cases,
                                    as_of=self.report["as_of"])
            self.assertEqual(decision["decision"], "REVIEW")
            self.assertEqual(decision["reason"], "INVALID_MARKET_DATA")
            self.assertIsNone(decision["margin_quality_pct"])

    def test_margin_and_decay_come_from_system_policy(self):
        self.report["quote_usd"] = 1050
        default = self.decision()
        self.assertEqual(default["min_margin"], 0.10)
        self.assertEqual(default["decision"], "REVIEW")
        no_margin = MarginPolicy(min_margin=Decimal("0"), half_life_days=30, target_quality=Decimal("0.95"))
        self.assertEqual(self.decision(policy=no_margin)["decision"], "MARGIN_PASS")
        fast_decay = MarginPolicy(min_margin=Decimal("0.10"), half_life_days=1, target_quality=Decimal("0.95"))
        self.assertAlmostEqual(self.decision(policy=fast_decay)["event_probability"], 0.5, places=6)
        with self.assertRaises(ValueError):
            MarginPolicy(min_margin=Decimal("1"), half_life_days=30, target_quality=Decimal("0.95"))

    def test_unknown_impact_and_duplicates(self):
        self.report.pop("event_costs")
        self.assertEqual(self.decision()["reason"], "COST_IMPACT_UNKNOWN")
        self.cases.append(self.cases[0])
        self.assertEqual(self.decision()["reason"], "INVALID_MARKET_DATA")
