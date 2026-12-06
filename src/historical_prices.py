"""Frozen Jan-Oct 2025 posted-price quantiles for a directed lane and equipment."""
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP

COLUMNS = ["pickup", "delivery", "equipment"]
START, END = "2025-01-01", "2025-10-31"


def price_book(clean_history):
    groups = defaultdict(list)
    for row in clean_history.itertuples():
        if START <= str(row.date)[:10] <= END:
            groups[(row.pickup, row.delivery, row.equipment)].append(
                (Decimal(str(row.posted_rate)), str(row.load_id))
            )
    result = {}
    for key, rows in groups.items():
        rows.sort()
        def quantile(percent):
            left, remainder = divmod((len(rows) - 1) * percent, 100)
            value = rows[left][0]
            if remainder:
                value += (rows[left + 1][0] - value) * remainder / 100
            return float(value.quantize(Decimal(".01"), rounding=ROUND_HALF_UP))
        result[key] = dict(p49_usd=quantile(49), p50_usd=quantile(50), p51_usd=quantile(51),
                           reference_n=len(rows), median_ids="|".join(dict.fromkeys(
                               [rows[(len(rows)-1)//2][1], rows[len(rows)//2][1]])))
    return result
