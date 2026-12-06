import unittest

import numpy as np
import pandas as pd

from src.decision import PriceEnvelope, envelope_guardrail


class QuoteEnvelopeTests(unittest.TestCase):
    def test_group_alignment_sparse_and_inclusive_bounds(self):
        history = pd.DataFrame({
            "equipment": ["Van", "Van", "Flatbed"],
            "distance": [100., 100., 100.],
            "posted_rate": [100., 200., 150.],
        })
        loads = pd.DataFrame({
            "equipment": ["Flatbed", "Van", "Other", "Van", "Van", "Van", "Other"],
            "distance": [100.] * 7,
        }, index=[4, 4, 2, 6, 8, 9, 10])
        prices = np.array([500, 100, 500, 200, 99, 201, np.nan])
        envelope = PriceEnvelope.for_loads(history, loads)
        flags = envelope.flags(prices, tol=0, min_n=2)
        self.assertEqual(flags.index.tolist(), loads.index.tolist())
        self.assertEqual(flags.tolist(), ["SPARSE_COMPARABLE", "OK", "UNSEEN_GROUP", "OK",
                                          "BELOW_ENVELOPE", "ABOVE_ENVELOPE", "REJECTED"])
        _, counts = envelope_guardrail(history, loads, prices, tol=0, min_n=2)
        self.assertEqual(counts["OK"], 2)
