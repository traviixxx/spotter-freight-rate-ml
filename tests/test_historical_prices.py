import unittest

import pandas as pd

from src.historical_prices import price_book


class HistoricalPricesTests(unittest.TestCase):
    def test_fixed_window_direction_equipment_even_median(self):
        columns = ['load_id', 'pickup', 'delivery', 'equipment', 'date', 'posted_rate']
        history = pd.DataFrame([
            ('A','X','Y','Van','2025-01-01',100.00),
            ('B','X','Y','Van','2025-10-31',200.01),
            ('C','X','Y','Van','2025-11-01',900),
            ('D','Y','X','Van','2025-03-01',500),
            ('E','X','Y','Reefer','2025-03-01',700)], columns=columns)
        ref = price_book(history)['X','Y','Van']
        self.assertEqual(ref['p50_usd'], 150.01)
        self.assertEqual(ref['reference_n'], 2)
        self.assertEqual(ref['median_ids'], 'A|B')
