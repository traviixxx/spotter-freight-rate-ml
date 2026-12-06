# 2–3 Minute Loom Video Walkthrough Guide (Spotter AI ML Assessment · Refactored v2.0)

> **Recording Checklist (per Assessment Instructions):**
> - **Duration:** 2:15 – 2:50 (strictly within 2–3 minutes)
> - **Camera:** **ON** (screen + webcam bubble)
> - **Interactive Animation Deck (Recommended):** Open `reports/loom_animations/loom_studio.html` in Chrome (full-screen `F11`).
>   - Press **`Space`** to start the **02:45 Auto-Run Director** (auto-switches scenes at `0:50`, `1:25`, and `2:10`), or use **`←` / `→`** (`1`–`4`) to switch scenes manually.
>   - Press **`T`** to toggle the bottom **Speaker Cue Teleprompter** (keep ON while rehearsing, press `T` to hide during final recording if desired).
> - **Standalone Diagram Assets (`reports/loom_animations/`):**
>   - `pipeline_flow_dashmotion.html` & `hybrid_architecture_dashmotion.html` (standalone Dashmotion animated SVGs; the second file keeps its old name but shows the Log-Ridge + TPS + Lane EB architecture)
>   - `ml_pipeline_flowchart.drawio` & `inference_sequence_diagram.drawio` (editable draw.io files with `flowAnimation=1`)
> - **Optional live demo:** `reports/Spotter_AI_Pricing_Dashboard.html` (offline replay: daily score heatmap, quote markdown slider, source-outage alert).
> - **Numbers in this script** come from `reports/validation_metrics.json`, `reports/inference_summary.json` and `reports/Spotter_AI_Compare_baseline_vs_main.md`.

---

## Time-Boxed Speaking Script (English — Ready to Deliver)

### 1. Key Findings & Data-Quality Issues (0:00 – 0:50)
*(Show Scene 01 of `loom_studio.html`, or Page 1 of `Spotter_AI_Freight_Rate_Report.pdf`)*

"Hi, I'm [Your Name], and here is a quick walkthrough of my solution for the Spotter Freight Rate Prediction challenge.

Comparing the 48,000 development loads with the 12,000 validation loads surfaced two distribution shifts and three data-quality traps:
- First, **time and space**: development data spans **January through October 2025** across 64 cities, while validation covers **November and December** — two months into the future — and adds **8 unseen cities** such as Chicago, Laredo and San Diego, about **12.1% of validation loads**.
- Second, **`quote_signal` is a label leak, not concept drift**: on the clean 98% of rows it is a near-exact copy of rate-per-mile (`|r| = 0.997`), sign-flipped in some months and scrambled in August. On raw rows the corrupted labels hide this and the correlation looks like ±0.48. I block it from every model.
- Third, **corrupted entries**: **677 labels (1.4%)** are 0.2–0.4× or 2.2–5.4× rate corruptions; a relative 6-MAD log-residual gate quarantines them into `reports/label_quarantine.csv`. **292 train and 145 validation weights are sign-flipped** and repaired with `abs(weight)`."

### 2. Validation & Split Strategy (0:50 – 1:25)
*(Scene 02: animated hygiene flow + fold timeline)*

"Because of the 2-month horizon and the unseen cities, a random 80/20 split leaks same-day market conditions — a standalone GBDT looks like $50 on a random split but $64 on September–October.

So everything is judged **out-of-time**:
1. **4 expanding-window folds**, each forecasting the next two months (`Jan–Apr → May–Jun` through `Jan–Aug → Sep–Oct`), with a **paired day-block bootstrap** for every ablation.
2. **Three disjoint 8-city holdouts**, including the edge of the city map, to measure spatial generalization.
3. **Disjoint conformal calibration** — no load, day or city shared between calibration and test."

### 3. Model Choice & December Forecast Results (1:25 – 2:10)
*(Scene 03: architecture, benchmark toggle, December chart)*

"The final model is deliberately simple:
- **Stage 1** is a **standardized log-Ridge** with a continuous time trend, end-of-quarter ramps by equipment, and `market_index` — fitted on the day-mean index during training to avoid attenuation, but reading only each row's own index at serving time, so a load gets the same price alone or in a batch. **2D Thin-Plate Splines** carry city effects to the 8 unseen cities: **1.39–1.43% MAPE** on held-out cities.
- **Stage 2** is **lane Empirical Bayes** with the shrinkage constant estimated from variance components, **k = 2.29**, calibration slope **1.02**.
- **Stage 3** is a **decision layer**: 90% tiered conformal bands and an envelope guardrail.

Across the four folds it scores **98.70 (1 − WAPE)** with **1.29% MAPE**. Compared with my earlier tree hybrid on the same rows, it **ties once there are six months of history** — F2–F4 RMSE **$41.14 vs $41.22** — and is weaker with only four months, which I report rather than hide. In exchange it is deterministic, fits in under a second, has no year-end price cliff, and refuses invalid inputs instead of pricing them. On the fixed December Lexington-to-Fort Wayne lane it runs **$844 to $884**, with mid-week peaks and the Q4 end-of-quarter rise."

### 4. Brief Code Walkthrough (2:10 – 2:45)
*(Scene 04, or switch to the IDE)*

"Walking briefly through the repository:
- `src/contracts.py` holds the serving input contract — per-row reject codes for unknown equipment, zero distance, unit errors and bad coordinates — and the training label gate.
- `src/features.py` builds idempotent features and the point-in-time market-index fallback; `src/model.py` fits Ridge, Thin-Plate Splines and lane Empirical Bayes.
- `train.py --validate` reproduces every number in the report and writes a manifest; `predict.py` verifies the artifact hash, library versions and forecast horizon before scoring; `tests/test_invariants.py` runs 8 invariant tests, and `score.py` validates both deliverables. Thank you for watching!"
