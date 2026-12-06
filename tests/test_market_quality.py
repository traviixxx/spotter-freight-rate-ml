"""Sales quote policy & batch decision regression cases. Run with python -m unittest discover -s tests."""
from decimal import Decimal
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.market_quality import MarginPolicy, assess_quote
from src.quote_decisions import sales_decisions


class MarketQualityTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        snapshot = json.loads((root / "examples/sales_market.json").read_text())
        self.report = snapshot["quotes"]["TE-000001"]
        self.cases = snapshot["outcomes"]

    def decision(self, p50=1000, **kwargs):
        return assess_quote(p50, self.report, self.cases, as_of=self.report["as_of"], **kwargs)

    def test_price_floor_at_cent_boundary(self):
        self.assertEqual(self.decision()["margin_quality_pct"], 60)
        self.assertEqual(self.decision()["floor_usd"], 1166.67)
        self.report["quote_usd"] = 1166.66
        self.assertEqual(self.decision()["decision"], "REVIEW")
        self.report["quote_usd"] = 1166.67
        self.assertEqual(self.decision()["decision"], "MARGIN_PASS")
        self.assertEqual(self.decision(envelope_ok=False)["reason"], "ENVELOPE_REVIEW")

    def test_unseen_lane_without_p50_still_evaluates_margin_and_floor(self):
        self.report["quote_usd"] = 855.16
        self.report["usual_costs"] = [[700, 1]]
        self.report["event_costs"] = [[750, 1]]
        res = self.decision(p50=None, model_band=(834.61, 876.22))
        self.assertIsNone(res["p50_usd"])
        self.assertIsNone(res["floor_multiplier"])
        self.assertEqual(res["quote_usd"], 855.16)
        self.assertEqual(res["margin_quality_pct"], 100.0)
        self.assertEqual(res["floor_usd"], 833.34)
        self.assertEqual(res["decision"], "MARGIN_PASS")

        no_report = assess_quote(None, None, self.cases, as_of=self.report["as_of"])
        self.assertEqual(no_report["reason"], "NO_HISTORICAL_REFERENCE")

    def test_model_band_blocks_underpriced_self_declared_cost_quotes(self):
        self.report["usual_costs"] = [[500, 1]]
        self.report["event_costs"] = [[500, 1]]
        self.report["quote_usd"] = 700
        blocked = self.decision(model_band=(834.61, 876.22))
        self.assertEqual(blocked["decision"], "REVIEW")
        self.assertEqual(blocked["reason"], "OUTSIDE_MODEL_BAND")
        self.report["quote_usd"] = 855.16
        passed = self.decision(model_band=(834.61, 876.22))
        self.assertEqual(passed["decision"], "MARGIN_PASS")

    def test_stale_decayed_evidence_and_sub_95_rounding(self):
        ancient = [
            {
                "event_id": "ancient-1yr",
                "cohort": self.report["cohort"],
                "reported_at": "2024-11-01T08:00:00Z",
                "resolved_at": "2024-11-05T08:00:00Z",
                "occurred": False,
            }
        ]
        stale = assess_quote(1000, self.report, ancient, as_of=self.report["as_of"])
        self.assertEqual(stale["reason"], "NO_RESOLVED_CASES")
        self.assertIsNone(stale["event_probability"])
        self.assertIsNone(stale["margin_quality_pct"])

        # 18 1-second-old false cases give quality = 94.9999988% (< 95%): must floor to 94.99, never 95.0
        near_95 = [
            {
                "event_id": f"f-{i}",
                "cohort": self.report["cohort"],
                "reported_at": "2025-11-01T07:59:59Z",
                "resolved_at": "2025-11-01T08:00:00Z",
                "occurred": False,
            }
            for i in range(18)
        ]
        res_95 = assess_quote(1000, self.report, near_95, as_of="2025-11-01T08:00:00Z")
        self.assertEqual(res_95["decision"], "REVIEW")
        self.assertEqual(res_95["reason"], "BELOW_MARGIN_TARGET")
        self.assertEqual(res_95["margin_quality_pct"], 94.99)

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
        for field, value in (
            ("min_margin", 0),
            ("half_life_days", 1),
            ("target_quality", 0.5),
            ("min_evidence_weight", 0),
        ):
            decision = assess_quote(
                1000, dict(self.report, **{field: value}), self.cases, as_of=self.report["as_of"]
            )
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
        fast_decay = MarginPolicy(
            min_margin=Decimal("0.10"),
            half_life_days=1,
            target_quality=Decimal("0.95"),
            min_evidence_weight=Decimal("0"),
        )
        self.assertAlmostEqual(self.decision(policy=fast_decay)["event_probability"], 0.5, places=6)
        with self.assertRaises(ValueError):
            MarginPolicy(min_margin=Decimal("1"), half_life_days=30, target_quality=Decimal("0.95"))

    def test_unknown_impact_and_duplicates(self):
        self.report.pop("event_costs")
        self.assertEqual(self.decision()["reason"], "COST_IMPACT_UNKNOWN")
        self.cases.append(self.cases[0])
        self.assertEqual(self.decision()["reason"], "INVALID_MARKET_DATA")

    def test_sales_decisions_batch_fault_isolation_and_unseen_lane_pass(self):
        history = pd.DataFrame(
            {
                "load_id": [f"H-{i}" for i in range(35)],
                "date": ["2025-10-15"] * 35,
                "pickup": ["A"] * 35,
                "delivery": ["B"] * 35,
                "equipment": ["Dry Van"] * 35,
                "distance": [400.0] * 35,
                "posted_rate": [800.0 + (i % 5) * 10.0 for i in range(35)],
            }
        )
        loads = pd.DataFrame(
            {
                "load_id": ["L-SEEN", "L-UNSEEN", "L-BAD-DATE"],
                "date": ["2025-11-05", "2025-11-05", "2025-10-15"],
                "pickup": ["A", "Chicago", "A"],
                "delivery": ["B", "Miami", "B"],
                "equipment": ["Dry Van", "Dry Van", "Dry Van"],
                "distance": [400.0, 400.0, 400.0],
            }
        )
        preds = pd.DataFrame(
            {
                "predicted_rate": [820.0, 830.0, np.nan],
                "status": ["OK", "OK", "OK"],
                "band_lo_90": [800.0, 805.0, 800.0],
                "band_hi_90": [845.0, 855.0, 845.0],
            }
        )
        rep_ok = {
            "source": "Desk",
            "event_id": "ev-1",
            "cohort": self.report["cohort"],
            "available_at": "2025-11-01T07:00:00Z",
            "as_of": "2025-11-01T08:00:00Z",
            "expires_at": "2025-11-02T07:00:00Z",
            "quote_usd": 825.0,
            "usual_costs": [[700, 1]],
            "event_costs": [[720, 1]],
        }
        market = {
            "quotes": {
                "L-SEEN": rep_ok,
                "L-UNSEEN": dict(rep_ok, event_id="ev-2", quote_usd=835.0),
                "L-BAD-DATE": dict(rep_ok, event_id="ev-3"),
            },
            "outcomes": self.cases,
        }
        details, _ = sales_decisions(loads, history, preds, market)
        self.assertEqual(details.loc[0, "decision"], "MARGIN_PASS")
        self.assertEqual(details.loc[1, "decision"], "MARGIN_PASS")
        self.assertTrue(pd.isna(details.loc[1, "p50_usd"]))
        self.assertEqual(details.loc[1, "quote_usd"], 835.0)
        self.assertEqual(details.loc[2, "decision"], "REVIEW")
        self.assertEqual(details.loc[2, "reason"], "SERVICE_DATE_IN_HISTORY")
