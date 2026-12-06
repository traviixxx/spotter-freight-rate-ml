"""Bundle the Sales mitigation worksheet, its pricing inputs and shared economics."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    keys = ["load_id", "date", "pickup", "delivery", "equipment"]
    prices = ["p49_usd", "p50_usd", "p51_usd", "predicted_rate"]
    decisions = pd.read_csv(ROOT / "reports/validation_pricing_decisions.csv", usecols=keys + prices)
    loads = pd.read_csv(ROOT / "data/validation.csv", usecols=keys + ["weight"])
    data = loads.merge(decisions, on=keys, how="left", validate="one_to_one")
    if data.predicted_rate.isna().any():
        raise ValueError("Every shipment must have a matching model prediction")
    # One row per line keeps changes to individual loads reviewable in Git.
    rows = json.loads(data[keys + ["weight"] + prices].to_json(orient="values"))
    payload = "[\n" + ",\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n]"
    template = (ROOT / "src/templates/sales_mitigation.html").read_text()
    page = template.replace("/* SHARED_ECONOMICS */", (ROOT / "reports/sales_economics.js").read_text())
    page = page.replace("/* LOAD_DATA */", payload.replace("<", "\\u003c"))
    (ROOT / "reports/Sales_Mitigation_Dashboard.html").write_text(page)


if __name__ == "__main__":
    main()
