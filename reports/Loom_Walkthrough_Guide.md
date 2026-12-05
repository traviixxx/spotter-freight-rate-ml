# 2–3 Minute Loom Video Walkthrough Guide (Spotter AI ML Assessment)

> **Recording Checklist (per Assessment Instructions):**
> - **Duration:** 2:15 – 2:50 (strictly within 2–3 minutes)
> - **Camera:** **ON** (screen + webcam bubble)
> - **Interactive Animation Deck (Recommended):** Open `reports/loom_animations/loom_studio.html` in Chrome (full-screen `F11`).
>   - Press **`Space`** to start the **02:45 Auto-Run Director** (auto-switches scenes at `0:50`, `1:25`, and `2:10`), or use **`←` / `→`** (`1`–`4`) to switch scenes manually.
>   - Press **`T`** to toggle the bottom **Speaker Cue Teleprompter** (keep ON while rehearsing, press `T` to hide during final recording if desired).
> - **Standalone Diagram Assets (`reports/loom_animations/`):**
>   - `pipeline_flow_dashmotion.html` & `hybrid_architecture_dashmotion.html` (standalone Dashmotion animated SVGs)
>   - `ml_pipeline_flowchart.drawio` & `inference_sequence_diagram.drawio` (editable draw.io files with `flowAnimation=1`)

---

## Time-Boxed Speaking Script (English — Ready to Deliver)

### 1. Key Findings & Data-Quality Issues (0:00 – 0:50)
*(Show Page 1 of `Spotter_AI_Freight_Rate_Report.pdf` — Figure 1)*

"Hi, I'm [Your Name], and here is a quick walkthrough of my solution for the Spotter Freight Rate Prediction challenge.

Starting with exploratory data analysis, comparing the 48,000 development loads against the 12,000 validation loads surfaced two critical distribution shifts and four data-quality traps:
- First, **time and space**: development data spans **January through October 2025** across 64 cities, whereas validation spans **November and December 2025** — strictly two months into the future — and introduces **8 completely unseen cities** like Chicago, Laredo, Charlotte, and San Diego, affecting **12.1% of validation loads**.
- Second, **`quote_signal` is a concept-drift trap**: as shown in Figure 1A, its correlation with rate-per-mile flips signs across months — `+0.48` in Jan–Mar, Jun, and Sep, `-0.47` in Apr–May, Jul, and Oct — and collapses to pure uncorrelated Gaussian noise in August and in Nov–Dec validation. Dropping `quote_signal` prevented severe out-of-time overfitting.
- Third, **corrupted entries**: roughly **1.4% of training targets** are random `0.3x` or `4x` rate corruptions, **292 train and 145 validation weights are sign-flipped negatives** which we fix via `abs(weight)`, and missing `market_index` values are imputed using same-day batch averages — since within-day standard deviation is only `0.025` — backed by a leak-free harmonic + day-of-week forecaster trained strictly on `train_test.csv` for standalone inputs like the December chart."

### 2. Validation & Split Strategy (0:50 – 1:25)
*(Scroll to Section 1 & Benchmark Table in PDF)*

"Because of both the 2-month future horizon and the 8 unseen cities, a random 80/20 split leaks same-day market conditions and masks extrapolation errors.

Instead, I built a **two-axis validation framework**:
1. **4-Fold Expanding-Window Temporal Cross-Validation** with an exact 2-month forecast horizon (`Jan–Apr → May–Jun`, `Jan–Jun → Jul–Aug`, `Jan–Jul → Aug–Sep`, and `Jan–Aug → Sep–Oct`), pairing standard months with End-of-Quarter surge months just like November and December.
2. A **Spatio-Temporal Unseen-City Holdout**, masking 8 geographically diverse cities out of training to directly measure spatial generalization."

### 3. Model Choice & December Forecast Results (1:25 – 2:10)
*(Show Section 3 & Figure 3 `candidate_december.png` in PDF)*

"Pure gradient-boosted trees plateau on continuous time trends beyond October 31 and step-discretize lat/lon coordinates, while linear models miss 4D origin-destination corridor interactions.

I therefore designed a **3-Stage Hybrid Model** in log-rate space with Duan's smearing correction:
- **Stage 1** fits a regularized Structural Ridge model over log-distance B-splines, an S-curve payload basis, `market_index`, equipment-specific **End-of-Quarter surge ramps**, and **2D Thin-Plate Spline (`RBFInterpolator`)** surfaces over city fixed effects — which achieve **95% to 98% leave-one-city-out $R^2$** on unseen cities.
- **Stage 2** trains a **5-fold out-of-fold multi-seed HistGradientBoosting residual ensemble** on 4D corridor geometry and road circuity.
- **Stage 3** applies **Empirical Bayes shrinkage** on repeat lanes.

Across 4-fold temporal CV, this Hybrid Ensemble cut RMSE from **$69** for standalone GBDT and **$96** for Random Forest down to **$43.15** (**1.26% MAPE**, **$0.999$ $R^2$**), and cut unseen-city RMSE to **$56.56**. On the fixed December Lexington-to-Fort Wayne chart, it cleanly captures both the mid-week tender cycle and the Q4 End-of-Quarter capacity tightenings."

### 4. Brief Code Walkthrough (2:10 – 2:45)
*(Switch to IDE showing `src/features.py`, `src/model.py`, `train.py`, `predict.py`)*

"Walking briefly through the repository:
- `src/features.py` encapsulates `MarketIndexForecaster` and `FreightFeatureProcessor` — handling coordinate backfilling, `abs(weight)` repair, two-tier `market_index` imputation, geodesic corridor geometry, and equipment-interacted EOQ features.
- `src/model.py` implements `HybridFreightRateModel`, including two-stage training outlier denoising, Joint Structural + Thin-Plate Spline Stage 1, 5-fold out-of-fold residual GBDT Stage 2, and Empirical Bayes lane shrinkage in Stage 3.
- `train.py --validate` reproduces all CV benchmarks and trains the final artifact, `predict.py` generates `validation_predictions.csv` and the 31 December predictions, and `score.py` validates everything cleanly. Thank you for watching!"
