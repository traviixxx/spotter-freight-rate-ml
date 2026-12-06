"""s03: Audit Sales HTML/JS desk consistency (Pricing vs Mitigation) and test FTL weight-cost assumption against data."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python s03_sales_desk_and_economics_audit.py <snapshot_dir>")
    snap = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(snap))

    from src.contracts import filter_training_labels

    # 1. Audit JS sales_economics.js behavior on mixed seen/unseen loads via JavaScriptCore
    jsc_bin = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
    js_probe = Path("/tmp/s03_js_probe.js")
    js_probe.write_text(
        f"""
        load({json.dumps(str(snap / "reports/sales_economics.js"))});
        const {{quoteScenarios, summarizePeriod, loadEconomics}} = globalThis.salesEconomics;
        const terms = {{cargo: 'Dry goods', fixed: 40000, rate: 1500, capacity: 42000, requested: 35000, margin: 1000, deduction: 0}};

        // Case 1: Unseen-city load (reference = undefined) before typing Ask vs with Ask
        const unseenNoAsk = quoteScenarios(undefined, NaN, terms);
        const unseenWithAsk = quoteScenarios(undefined, 320000, terms); // $3,200 long-haul unseen city

        // Case 2: Seen-lane short-haul load (P50 = $946.26) with Ask = $900
        const seenRef = {{p49_usd: 944.67, p50_usd: 946.26, p51_usd: 947.38}};
        const seenWithAsk = quoteScenarios(seenRef, 90000, terms);

        // Period summary over the 2 saved loads (1 seen short-haul + 1 unseen long-haul)
        const summary = summarizePeriod([{{lines: seenWithAsk}}, {{lines: unseenWithAsk}}]);

        print(JSON.stringify({{
          levels_in_quoteScenarios_seen: seenWithAsk.map(r => r.name),
          levels_in_quoteScenarios_unseen_no_ask: unseenNoAsk.map(r => r.name),
          levels_in_quoteScenarios_unseen_with_ask: unseenWithAsk.map(r => r.name),
          mixed_period_summary: summary
        }}, null, 2));
        """
    )
    proc = subprocess.run([jsc_bin, str(js_probe)], capture_output=True, text=True, check=True)
    print("=== AUDIT 3A: JS SALES_ECONOMICS SCENARIO & PERIOD SUMMARY AUDIT ===")
    print(proc.stdout.strip())

    # 2. Check empirical weight sensitivity in Truckload data & FreightRateModel vs JS linear weight cost
    print("\n=== AUDIT 3B: TRUCKLOAD WEIGHT ELASTICITY IN DATA & MODEL VS LINEAR WEIGHT COST ASSUMPTION ===")
    train_raw = pd.read_csv(snap / "data/train_test.csv")
    clean = filter_training_labels(train_raw).clean_frame
    model = joblib.load(snap / "models/freight_rate_model.joblib")

    # Hold TE-000001 fixed and sweep weight from 5,000 lb to 48,000 lb
    val_df = pd.read_csv(snap / "data/validation.csv")
    base_row = val_df.iloc[[0]].copy()
    weights = [5_000, 10_000, 20_000, 30_000, 40_000, 42_000, 48_000]
    sweep = pd.concat([base_row.assign(weight=float(w)) for w in weights], ignore_index=True)
    det = model.predict_with_details(sweep, strict=True)

    print("Weight sweep on TE-000001 (Baton Rouge -> Mobile, Flatbed, 319.3 mi) vs Demo JS Cost (fixed=$400 + $15/1000lb):")
    p_40k = float(det.loc[weights.index(40_000), "predicted_rate"])
    c_40k = 400.0 + 15.0 * 40.0  # $1,000 in demo profile
    for w, pred, fw in zip(weights, det["predicted_rate"], det["factor_weight"]):
        demo_cost = 400.0 + 15.0 * (w / 1000.0)
        print(
            f"  weight={w:6,d} lb | model_pred=${pred:7.2f} ({(pred/p_40k - 1)*100:+6.2f}% vs 40k) "
            f"| factor_weight={fw:.4f} | demo_JS_cost=${demo_cost:7.2f} ({(demo_cost/c_40k - 1)*100:+6.2f}% vs 40k)"
        )

    # Also check across all clean training data: variance of log(posted_rate) explained by distance, equipment, weight
    valid_w = clean.dropna(subset=["weight"]).copy()
    valid_w["w_abs"] = valid_w["weight"].abs()
    y_log = np.log(valid_w["posted_rate"].to_numpy())
    r2_dist = np.corrcoef(np.log(valid_w["distance"].to_numpy()), y_log)[0, 1] ** 2
    # Partial correlation of weight with log(RPM)
    log_rpm = np.log(valid_w["posted_rate"].to_numpy() / valid_w["distance"].to_numpy())
    r2_w_on_rpm = np.corrcoef(valid_w["w_abs"].to_numpy(), log_rpm)[0, 1] ** 2
    q10_w, q90_w = np.quantile(valid_w["w_abs"], [0.10, 0.90])
    print(f"\nEmpirical clean train_test.csv (n={len(valid_w):,} with non-null weight):")
    print(f"  Weight P10..P90 range: {q10_w:,.0f} lb .. {q90_w:,.0f} lb (median={valid_w['w_abs'].median():,.0f} lb)")
    print(f"  R^2(log distance, log posted_rate) = {r2_dist:.4f}")
    print(f"  R^2(|weight|, log RPM)             = {r2_w_on_rpm:.4f}")

    # 3. Check Advanced curve behavior on validation loads WITH vs WITHOUT market_index
    sales_ref_text = (snap / "reports/sales_reference.js").read_text()
    prefix = "globalThis.salesReference="
    payload = json.loads(sales_ref_text[len(prefix) :].rstrip(";\n"))
    loads_arr = payload["loads"]
    mi_missing_mask = val_df["market_index"].isna().to_numpy()
    curves = np.array([row[10] for row in loads_arr], dtype=float) / 100.0  # shape (12000, 61)
    rel_span = (curves.max(axis=1) - curves.min(axis=1)) / curves.mean(axis=1) * 100.0
    print("\n=== AUDIT 3C: ADVANCED 61-DAY CURVE AMPLITUDE (PRESENT MI VS MISSING MI) ===")
    print(
        f"  Loads WITH shipment MI (n={int((~mi_missing_mask).sum()):,}): "
        f"median 61-day max-min span = {np.median(rel_span[~mi_missing_mask]):.2f}% (FROZEN shipment MI across all 61 days)"
    )
    print(
        f"  Loads MISSING shipment MI (n={int(mi_missing_mask.sum()):,}): "
        f"median 61-day max-min span = {np.median(rel_span[mi_missing_mask]):.2f}% (USES daily MarketIndexForecaster across 61 days)"
    )


if __name__ == "__main__":
    main()
