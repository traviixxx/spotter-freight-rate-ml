# Freight Rate Prediction — Spotter AI ML Engineer Assessment

End-to-end machine learning pipeline for truckload spot freight rate prediction, addressing temporal concept drift, corrupted historical targets, missing/sign-flipped features, and spatial network expansion to unseen cities.

## Repository Structure

```text
.
├── data/
│   ├── train_test.csv                      # 48,000 labeled loads (Jan 1 – Oct 31, 2025)
│   ├── validation.csv                      # 12,000 evaluation loads (Nov 1 – Dec 31, 2025)
│   ├── validation_predictions_template.csv # 12,000 load_id template
│   └── december_chart_inputs.csv           # 31 fixed-lane December 2025 inputs & predictions
├── src/
│   ├── __init__.py
│   ├── features.py                         # Data hygiene, MarketIndexForecaster & feature engineering
│   ├── model.py                            # Hybrid Structural + Thin-Plate Spline + GBDT + Lane-EB model
│   └── generate_report.py                  # Automated PDF & DOCX technical report generator
├── models/
│   └── freight_rate_model.joblib           # Serialized final model artifact
├── reports/
│   ├── Spotter_AI_Freight_Rate_Report.pdf  # Submission PDF report (includes candidate_december.png)
│   ├── Spotter_AI_Freight_Rate_Report.docx # Submission DOCX report
│   ├── Loom_Walkthrough_Guide.md           # 2–3 minute Loom presentation script & talking points
│   ├── validation_metrics.json             # Reproducible CV & spatio-temporal holdout metrics
│   └── figures/                            # Diagnostic charts used in the report
├── scorer_results/
│   └── candidate_december.png              # Fixed December prediction chart produced by score.py
├── train.py                                # Model training & expanding-window validation entrypoint
├── predict.py                              # Generates validation_predictions.csv & December predictions
├── score.py                                # Provided Spotter AI output validator & chart generator
├── validation_predictions.csv              # Final 12,000 load_id,predicted_rate submission file
├── requirements.txt                        # Python dependencies
└── Freight_Rate_ML_Assessment.pdf          # Assessment instructions
```

## Setup & Run Instructions

### 1. Install Dependencies

Python 3.10+ (tested on Python 3.13) with zero system-level C++/OpenMP dependencies required:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Train the Final Model (Optional: Run Full Validation Benchmark Suite)

Train the final `HybridFreightRateModel` on `data/train_test.csv` (~14 seconds):

```bash
python train.py
```

To also run the complete reproducible validation suite (Random 80/20 vs. Temporal Split comparison, 4-Fold Expanding-Window 2-Month Horizon Temporal CV, and 8-Unseen-City Spatio-Temporal Holdout) and export `reports/validation_metrics.json`:

```bash
python train.py --validate
```

### 3. Generate Final Validation & December Predictions

Predict all 12,000 rows in `data/validation.csv` (saving `validation_predictions.csv`) and fill `predicted_rate` in `data/december_chart_inputs.csv`:

```bash
python predict.py
```

### 4. Validate Outputs & Generate Official December Chart

Run the provided scorer to verify schemas, IDs, and generate `scorer_results/candidate_december.png`:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Methodology Summary

1. **Two-Axis Validation Split Design:**
   - `data/train_test.csv` covers **Jan 1 – Oct 31, 2025** (64 cities), whereas `data/validation.csv` spans **Nov 1 – Dec 31, 2025** (2 months forward) and introduces **8 completely unseen cities** (`Chicago, Laredo, San Diego, Charlotte, Norfolk, Allentown, Jackson, Knoxville` — **12.06%** of validation loads).
   - Instead of a leaky random 80/20 split, we validate via **4-Fold Expanding-Window 2-Month Horizon Temporal CV** (`Jan–Apr → May–Jun`, `Jan–Jun → Jul–Aug`, `Jan–Jul → Aug–Sep`, `Jan–Aug → Sep–Oct`) paired with a **Spatio-Temporal Unseen-City Holdout** masking 8 geographically diverse cities from training.
2. **Data Hygiene & Feature Engineering (`src/features.py`):**
   - **Dropped Spurious `quote_signal`:** Its correlation with rate-per-mile flips signs across development months (`+0.48` vs `-0.47`) and collapses to uncorrelated Gaussian noise (`r = +0.01`) in Nov–Dec validation.
   - **Target Outlier Denoising:** Filters ~1.4% random `~0.28x` and `~3.5x–5.3x` corrupted `posted_rate` rows during training only (`1.30 < RPM < 3.80` + `4.5 MAD` log-residual screen).
   - **Payload & Macro Index Repair:** Repairs sign-flipped negative `weight` values via `abs(weight)` and imputes missing `market_index` via same-date batch mean (within-day `std = 0.025`) with a leak-free harmonic + day-of-week `MarketIndexForecaster` fallback for standalone inference (`december_chart_inputs.csv`).
3. **Hybrid Model Architecture (`src/model.py`):**
   - **Stage 1:** Structural Log-Rate Ridge Regression (`log(distance)` B-splines, S-curve payload basis, `market_index`, equipment × End-of-Quarter `EOQ` surge ramps, continuous trend/harmonics) + Regularized City Fixed Effects interpolated to unseen cities via **2D Thin-Plate Splines (`RBFInterpolator`)** (`95.4%–97.6%` leave-one-city-out $R^2$).
   - **Stage 2:** 5-Fold Out-of-Fold Multi-Seed `HistGradientBoostingRegressor` residual ensemble learning 4D origin-destination corridor directionality and road circuity interactions.
   - **Stage 3:** Empirical Bayes (`James–Stein`) lane shrinkage + Duan's non-parametric smearing bias correction (`4-Fold Mean RMSE = $43.15`, `MAPE = 1.26%`, $R^2 = 0.9990$).
