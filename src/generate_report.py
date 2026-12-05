from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors, utils
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


TEAL_HEX = "#064A56"
TEAL_RL = colors.HexColor("#064A56")
ACCENT_RL = colors.HexColor("#0E7C86")
LIGHT_BG_RL = colors.HexColor("#F2F7F8")
BORDER_RL = colors.HexColor("#C5D5D8")
TEXT_RL = colors.HexColor("#1F2D30")


def generate_diagnostic_charts(
    train_path: Path, val_path: Path, metrics: dict, fig_dir: Path
) -> tuple[Path, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(train_path)
    va = pd.read_csv(val_path)
    tr["dt"] = pd.to_datetime(tr["date"])
    va["dt"] = pd.to_datetime(va["date"])
    tr["ym"] = tr["dt"].dt.strftime("%Y-%m")
    va["ym"] = va["dt"].dt.strftime("%Y-%m")
    tr["rpm"] = tr["posted_rate"] / tr["distance"]

    # Figure 1: quote_signal drift + city spatial distribution
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=180)

    months_tr = sorted(tr["ym"].unique())
    corrs_rpm = [tr.loc[tr["ym"] == m, "quote_signal"].corr(tr.loc[tr["ym"] == m, "rpm"]) for m in months_tr]
    corrs_dist_va = [
        -va.loc[va["ym"] == m, "quote_signal"].corr(va.loc[va["ym"] == m, "distance"])
        for m in sorted(va["ym"].unique())
    ]
    all_months = [m[5:] for m in months_tr] + ["11*", "12*"]
    all_vals = corrs_rpm + corrs_dist_va
    bar_colors = [
        "#064A56" if v > 0.1 else ("#C0392B" if v < -0.1 else "#7F8C8D") for v in all_vals
    ]

    ax = axes[0]
    ax.bar(all_months, all_vals, color=bar_colors, width=0.68)
    ax.axhline(0, color="#2C3E50", linewidth=0.9)
    ax.axvline(9.5, color="#34495E", linestyle="--", linewidth=1.1)
    ax.set_ylim(-0.62, 0.62)
    ax.set_title("A. quote_signal Regime Instability (2025)", loc="left", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Month of 2025 (*Nov-Dec: validation proxy corr w/ -distance)")
    ax.set_ylabel("Correlation with Rate-per-Mile")
    ax.grid(axis="y", color="#DCE4E6", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)

    # Panel B: Seen vs Unseen Cities map
    ax2 = axes[1]
    tr_cities = tr[["pickup", "pickup_lat", "pickup_lon"]].drop_duplicates("pickup")
    va_cities = va[["pickup", "pickup_lat", "pickup_lon"]].drop_duplicates("pickup")
    seen_set = set(tr_cities["pickup"])
    unseen_cities = va_cities[~va_cities["pickup"].isin(seen_set)]

    ax2.scatter(
        tr_cities["pickup_lon"],
        tr_cities["pickup_lat"],
        c="#064A56",
        s=36,
        alpha=0.80,
        label=f"Development Cities (n={len(tr_cities)})",
    )
    ax2.scatter(
        unseen_cities["pickup_lon"],
        unseen_cities["pickup_lat"],
        c="#D35400",
        s=85,
        marker="^",
        edgecolors="white",
        linewidths=0.7,
        label=f"Unseen Validation Cities (n={len(unseen_cities)})",
    )
    for _, row in unseen_cities.iterrows():
        ax2.annotate(
            row["pickup"],
            (row["pickup_lon"], row["pickup_lat"]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=7.5,
            color="#9C3D00",
            fontweight="bold",
        )
    ax2.set_title("B. Spatial Shift: 8 Unseen Validation Cities (12.1% of Loads)", loc="left", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Longitude")
    ax2.set_ylabel("Latitude")
    ax2.legend(loc="lower left", fontsize=8.2, frameon=True)
    ax2.grid(color="#DCE4E6", linewidth=0.6)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig1_path = fig_dir / "eda_drift_and_spatial.png"
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Validation Benchmark Chart
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=180)
    cv = metrics["expanding_temporal_cv"]
    model_labels = [
        ("Random_Forest", "Random Forest"),
        ("HistGradientBoosting", "HistGBR (GBDT)"),
        ("Structural_Ridge_TPS_LaneEB", "Structural + TPS + LaneEB"),
        ("Hybrid_Ensemble_Final", "Hybrid Ensemble (Final)"),
    ]
    names = [lbl for _, lbl in model_labels]
    mean_rmses = [cv[k]["mean"]["RMSE"] for k, _ in model_labels]
    colors_m = ["#8FA8AD", "#54828B", "#1B6B78", "#064A56"]

    ax = axes[0]
    bars = ax.barh(names, mean_rmses, color=colors_m, height=0.56)
    ax.invert_yaxis()
    for bar, val in zip(bars, mean_rmses):
        ax.text(val + 1.4, bar.get_y() + bar.get_height() / 2, f"${val:.2f}", va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(0, max(mean_rmses) * 1.18)
    ax.set_xlabel("4-Fold Expanding Temporal CV Mean RMSE ($)")
    ax.set_title("A. 4-Fold Expanding-Window CV (2-Month Horizon)", loc="left", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", color="#DCE4E6", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)

    st = metrics["spatio_temporal_holdout"]
    st_keys = [
        ("Raw_GBDT_Baseline", "Raw GBDT (w/ quote_signal)"),
        ("HistGradientBoosting", "Clean HistGBR"),
        ("Structural_Ridge_No_Spatial", "Structural (No TPS)"),
        ("Structural_Ridge_TPS_LaneEB", "Structural + TPS + LaneEB"),
        ("Hybrid_Ensemble_Final", "Hybrid Ensemble (Final)"),
    ]
    x = np.arange(len(st_keys))
    w = 0.36
    all_vals = [st[k]["all_sep_oct"]["RMSE"] for k, _ in st_keys]
    uns_vals = [st[k]["unseen_cities_only"]["RMSE"] for k, _ in st_keys]

    ax2 = axes[1]
    ax2.bar(x - w / 2, all_vals, width=w, color="#064A56", label="All Sep-Oct Loads")
    ax2.bar(x + w / 2, uns_vals, width=w, color="#D35400", label="8 Masked Unseen Cities")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in st_keys], rotation=18, ha="right", fontsize=8.3)
    ax2.set_ylabel("Holdout RMSE ($)")
    ax2.set_title("B. Spatio-Temporal Holdout (Sep-Oct + Unseen Cities)", loc="left", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(axis="y", color="#DCE4E6", linewidth=0.7)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig2_path = fig_dir / "validation_benchmarks.png"
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)

    return fig1_path, fig2_path


def build_pdf_report(
    pdf_path: Path,
    metrics: dict,
    december_chart_path: Path,
    fig1_path: Path,
    fig2_path: Path,
    val_preds_path: Path,
    dec_preds_path: Path,
) -> None:
    val_preds = pd.read_csv(val_preds_path)
    dec_preds = pd.read_csv(dec_preds_path)

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.60 * inch,
        bottomMargin=0.60 * inch,
        title="Spotter AI - Freight Rate Prediction Technical Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=23,
        textColor=TEAL_RL,
        alignment=0,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor("#4B6368"),
        spaceAfter=10,
    )
    h1_style = ParagraphStyle(
        "H1",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=TEAL_RL,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.2,
        textColor=TEXT_RL,
        spaceAfter=6,
    )
    bullet_style = ParagraphStyle(
        "BulletItem",
        parent=body_style,
        leftIndent=14,
        firstLineIndent=-9,
        spaceAfter=4,
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#4B6368"),
        alignment=1,
        spaceAfter=8,
    )

    th_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.3,
        leading=10.2,
        textColor=colors.white,
        alignment=2,
    )
    th_left_style = ParagraphStyle(
        "TableHeaderLeft",
        parent=th_style,
        alignment=0,
    )

    def proportional_image(img_path: Path, width_in: float) -> Image:
        iw, ih = utils.ImageReader(str(img_path)).getSize()
        w_pt = width_in * inch
        return Image(str(img_path), width=w_pt, height=w_pt * (ih / float(iw)))

    def styled_table(data: list[list[str]], col_widths: list[float]) -> Table:
        formatted = []
        for r_idx, row in enumerate(data):
            if r_idx == 0:
                formatted.append(
                    [
                        Paragraph(cell, th_left_style if c_idx == 0 else th_style)
                        for c_idx, cell in enumerate(row)
                    ]
                )
            else:
                formatted.append(row)
        tbl = Table(formatted, colWidths=col_widths, hAlign="CENTER")
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), TEAL_RL),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                    ("FONTSIZE", (0, 1), (-1, -1), 8.6),
                    ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG_RL]),
                    ("TEXTCOLOR", (0, 1), (-1, -1), TEXT_RL),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER_RL),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                    ("ALIGN", (0, 1), (0, -1), "LEFT"),
                ]
            )
        )
        return tbl

    story = []
    story.append(Paragraph("Freight Rate Prediction Assessment — Technical Report", title_style))
    story.append(
        Paragraph(
            "Machine Learning Engineer Assessment | Validation Strategy, Data Hygiene, Hybrid Architecture & December Forecast",
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.4, color=TEAL_RL, spaceAfter=8))

    # Section 1: Executive Summary & Data Split / Validation Approach
    story.append(Paragraph("1. Train/Test Data Audit & Validation Split Methodology", h1_style))
    story.append(
        Paragraph(
            "A rigorous inspection of <b>data/train_test.csv</b> (48,000 loads) versus <b>data/validation.csv</b> "
            "(12,000 loads) revealed that the evaluation target is <b>not</b> an i.i.d. random sample of the development "
            "distribution. Instead, the problem exhibits two simultaneous distribution shifts that directly govern "
            "how development data must be split and validated:",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Strict Out-of-Time Horizon (2 Months Forward):</b> Development data spans exactly 10 months "
            "(<b>2025-01-01 to 2025-10-31</b>), whereas final validation spans the subsequent 2 months "
            "(<b>2025-11-01 to 2025-12-31</b>), combining a standard month (November) with an End-of-Quarter (Q4) "
            "capacity-surge month (December). A random 80/20 split leaks same-day macro conditions (<i>market_index</i>), "
            "interpolates secular rate trends instead of testing forward extrapolation, and masks severe month-to-month "
            "concept drift in <i>quote_signal</i>.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "• <b>Spatial Network Expansion (8 Unseen Cities / 12.1% of Validation Loads):</b> Development data covers "
            "64 cities, whereas validation introduces <b>8 completely unseen cities</b> (<i>Chicago, Laredo, San Diego, "
            "Charlotte, Norfolk, Allentown, Jackson, Knoxville</i>), affecting <b>1,447 / 12,000 (12.06%)</b> validation "
            "loads and <b>1,461 (12.17%)</b> unseen origin-destination lanes. Pure temporal splitting on the 64 seen "
            "cities alone cannot detect overfitting to categorical city encodings.",
            bullet_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Two-Axis Validation Design:</b> To mirror both shifts without leakage, we implemented a dual validation "
            "protocol inside <i>train.py --validate</i>: "
            "(1) <b>4-Fold Expanding-Window 2-Month Horizon Temporal Cross-Validation</b> "
            "(<i>Jan–Apr → May–Jun</i>, <i>Jan–Jun → Jul–Aug</i>, <i>Jan–Jul → Aug–Sep</i>, and primary temporal holdout "
            "<i>Jan–Aug → Sep–Oct</i>), where three folds explicitly pair a non-EOQ month with a quarter-end surge month "
            "(June or September) just like Nov–Dec; and "
            "(2) <b>Spatio-Temporal Unseen-City Holdout</b>, training on <i>Jan–Aug</i> while completely masking 8 "
            "geographically diverse cities (<i>Baltimore, Buffalo, Dallas, Fresno, Madison, New Orleans, Phoenix, Savannah</i>) "
            "and evaluating on <i>Sep–Oct</i> across both all loads and masked unseen-city loads.",
            body_style,
        )
    )

    story.append(proportional_image(fig1_path, 6.95))
    story.append(
        Paragraph(
            "Figure 1: (A) Monthly correlation of quote_signal with rate-per-mile flips signs across development months and "
            "collapses to zero noise in Aug & Nov-Dec validation. (B) Geographic shift showing the 8 unseen validation cities.",
            caption_style,
        )
    )

    # Section 2: Data Quality Issues & Remediation
    story.append(Paragraph("2. Data-Quality Issues Identified & Domain Remediation", h1_style))
    dq_bullets = [
        "<b>1. Spurious / Sign-Flipping <i>quote_signal</i> (Dropped):</b> Correlation between <i>quote_signal</i> and "
        "rate-per-mile is +0.48 in Jan/Feb/Mar/Jun/Sep, flips to -0.47 in Apr/May/Jul/Oct, and collapses to -0.01 in Aug. "
        "In <i>validation.csv</i> (Nov–Dec), <i>quote_signal</i> has zero correlation with distance (+0.01), equipment, or "
        "<i>market_index</i> (mean 2.05, std 0.22 — pure Gaussian noise) and is absent from <i>december_chart_inputs.csv</i>. "
        "Retaining it causes severe out-of-time degradation; dropping it eliminates concept-drift risk.",
        "<b>2. Corrupted Target Outliers in Training Data (Two-Stage Denoising):</b> Exactly ~1.4% (677 / 48,000) of "
        "development rows contain corrupted <i>posted_rate</i> entries (~0.28x low or ~3.5x–5.3x high, e.g., $20,132 or "
        "$0.33/mi) distributed uniformly at random across dates and lanes. Filtering training targets via "
        "<i>1.30 &lt; RPM &lt; 3.80</i> plus a 4.5-MAD log-residual screen improves holdout error on <i>both</i> clean "
        "and unfiltered raw validation data (reducing raw temporal MAE from $110.38 to $85.0+).",
        "<b>3. Sign-Flipped & Missing Payload <i>weight</i>:</b> 292 development and 145 validation loads have negative "
        "weights mirroring valid payloads (-47,500 to -5,000 lb); loads below -35,000 lb exhibit the exact same rate premium "
        "as +35,000+ lb loads, proving sign-entry errors fixed via <i>abs(weight)</i>. Missing weights (300 train, 165 val) "
        "are imputed via training median alongside missingness and 47,500 lb legal-cap indicators.",
        "<b>4. Missing Macro <i>market_index</i> (Two-Tier Imputation):</b> <i>market_index</i> is a daily macro signal "
        "(within-day std = 0.025 vs overall std = 0.168) driven by a strong weekly cycle (+0.100 Thursday peak, -0.096 Sunday "
        "trough) and annual seasonality. Missing values (374 train, 249 val) use same-date batch means when ≥5 loads exist on "
        "that date, falling back to a leak-free harmonic + day-of-week <i>MarketIndexForecaster</i> trained strictly on "
        "<i>train_test.csv</i> for standalone inference such as <i>december_chart_inputs.csv</i>.",
    ]
    for item in dq_bullets:
        story.append(Paragraph(f"• {item}", bullet_style))

    # Section 3: Hybrid Model Architecture & Validation Benchmarks
    story.append(Paragraph("3. Hybrid Model Architecture & Quantitative Validation Results", h1_style))
    story.append(
        Paragraph(
            "Pure tree ensembles cannot extrapolate continuous temporal drift beyond Oct 31 and exhibit step-function "
            "artifacts on smooth 2D geographic surfaces, while purely linear models miss nonlinear 4D corridor interactions. "
            "We therefore engineered a three-stage <b>HybridFreightRateModel</b> in log-rate space with Duan's non-parametric "
            "smearing bias correction: "
            "(1) <b>Structural Ridge + City Fixed Effects + 2D Thin-Plate Spline (<i>RBFInterpolator</i>)</b> over "
            "B-splines of <i>log(distance)</i>, S-curve payload basis, <i>market_index</i>, equipment × End-of-Quarter (EOQ) "
            "surge ramps (<i>Mar, Jun, Sep, Dec</i>), and Thin-Plate Spline spatial interpolation for unseen cities "
            "(achieving 95.4% pickup and 97.6% delivery leave-one-city-out R²); "
            "(2) <b>5-Fold Out-of-Fold Multi-Seed HistGradientBoosting Residual Ensemble</b> capturing 4D origin-destination "
            "corridor directionality, road circuity, and higher-order interactions; and "
            "(3) <b>Empirical Bayes (James-Stein) Lane Shrinkage</b> on repeat origin-destination pairs.",
            body_style,
        )
    )

    cv = metrics["expanding_temporal_cv"]
    st = metrics["spatio_temporal_holdout"]
    sc = metrics["split_comparison"]

    split_rows = [
        ["Model / Pipeline Configuration", "Random 80/20 RMSE", "Temporal Sep-Oct RMSE", "Temporal Sep-Oct MAE", "Temporal Raw MAE"],
        [
            "Naive GBDT (Raw + quote_signal)",
            f"${sc['Naive_GBDT_Raw_With_QuoteSignal']['random_80_20_clean']['RMSE']:.2f}",
            f"${sc['Naive_GBDT_Raw_With_QuoteSignal']['temporal_sep_oct_clean']['RMSE']:.2f}",
            f"${sc['Naive_GBDT_Raw_With_QuoteSignal']['temporal_sep_oct_clean']['MAE']:.2f}",
            f"${sc['Naive_GBDT_Raw_With_QuoteSignal']['temporal_sep_oct_raw']['MAE']:.2f}",
        ],
        [
            "Clean GBDT (Drop quote_signal + Clean)",
            f"${sc['Clean_GBDT_No_QuoteSignal']['random_80_20_clean']['RMSE']:.2f}",
            f"${sc['Clean_GBDT_No_QuoteSignal']['temporal_sep_oct_clean']['RMSE']:.2f}",
            f"${sc['Clean_GBDT_No_QuoteSignal']['temporal_sep_oct_clean']['MAE']:.2f}",
            f"${sc['Clean_GBDT_No_QuoteSignal']['temporal_sep_oct_raw']['MAE']:.2f}",
        ],
        [
            "Hybrid Structural + TPS + GBDT + LaneEB",
            f"${sc['Hybrid_Structural_TPS_GBDT_LaneEB']['random_80_20_clean']['RMSE']:.2f}",
            f"${sc['Hybrid_Structural_TPS_GBDT_LaneEB']['temporal_sep_oct_clean']['RMSE']:.2f}",
            f"${sc['Hybrid_Structural_TPS_GBDT_LaneEB']['temporal_sep_oct_clean']['MAE']:.2f}",
            f"${sc['Hybrid_Structural_TPS_GBDT_LaneEB']['temporal_sep_oct_raw']['MAE']:.2f}",
        ],
    ]
    story.append(styled_table(split_rows, [2.55 * inch, 1.15 * inch, 1.25 * inch, 1.15 * inch, 1.05 * inch]))
    story.append(Spacer(1, 6))

    bench_rows = [
        ["Candidate Architecture", "4-Fold CV RMSE", "4-Fold CV MAE", "4-Fold MAPE", "Spatio-Temp All RMSE", "8 Unseen Cities RMSE"],
        [
            "Random Forest (Engineered)",
            f"${cv['Random_Forest']['mean']['RMSE']:.2f}",
            f"${cv['Random_Forest']['mean']['MAE']:.2f}",
            f"{cv['Random_Forest']['mean']['MAPE_pct']:.2f}%",
            f"${st['Random_Forest']['all_sep_oct']['RMSE']:.2f}",
            f"${st['Random_Forest']['unseen_cities_only']['RMSE']:.2f}",
        ],
        [
            "HistGradientBoosting (GBDT)",
            f"${cv['HistGradientBoosting']['mean']['RMSE']:.2f}",
            f"${cv['HistGradientBoosting']['mean']['MAE']:.2f}",
            f"{cv['HistGradientBoosting']['mean']['MAPE_pct']:.2f}%",
            f"${st['HistGradientBoosting']['all_sep_oct']['RMSE']:.2f}",
            f"${st['HistGradientBoosting']['unseen_cities_only']['RMSE']:.2f}",
        ],
        [
            "Structural Ridge + TPS + LaneEB",
            f"${cv['Structural_Ridge_TPS_LaneEB']['mean']['RMSE']:.2f}",
            f"${cv['Structural_Ridge_TPS_LaneEB']['mean']['MAE']:.2f}",
            f"{cv['Structural_Ridge_TPS_LaneEB']['mean']['MAPE_pct']:.2f}%",
            f"${st['Structural_Ridge_TPS_LaneEB']['all_sep_oct']['RMSE']:.2f}",
            f"${st['Structural_Ridge_TPS_LaneEB']['unseen_cities_only']['RMSE']:.2f}",
        ],
        [
            "Hybrid Ensemble (Final Selected)",
            f"${cv['Hybrid_Ensemble_Final']['mean']['RMSE']:.2f}",
            f"${cv['Hybrid_Ensemble_Final']['mean']['MAE']:.2f}",
            f"{cv['Hybrid_Ensemble_Final']['mean']['MAPE_pct']:.2f}%",
            f"${st['Hybrid_Ensemble_Final']['all_sep_oct']['RMSE']:.2f}",
            f"${st['Hybrid_Ensemble_Final']['unseen_cities_only']['RMSE']:.2f}",
        ],
    ]
    story.append(
        styled_table(
            bench_rows,
            [2.05 * inch, 0.98 * inch, 0.95 * inch, 0.88 * inch, 1.15 * inch, 1.14 * inch],
        )
    )
    story.append(Spacer(1, 6))
    story.append(proportional_image(fig2_path, 6.95))
    story.append(
        Paragraph(
            "Figure 2: Quantitative benchmark across 4-Fold Expanding Temporal CV and Spatio-Temporal Unseen-City Holdout.",
            caption_style,
        )
    )

    # Section 4: Fixed December Prediction Chart (KeepTogether for clean presentation)
    dec_block = [
        Paragraph("4. Fixed December 2025 Prediction Chart & Operational Interpretation", h1_style),
        Paragraph(
            f"Final predictions were generated for all <b>{len(val_preds):,}</b> loads in <i>validation.csv</i> "
            f"(mean <b>${val_preds['predicted_rate'].mean():,.2f}</b>, median <b>${val_preds['predicted_rate'].median():,.2f}</b>, "
            f"range <b>${val_preds['predicted_rate'].min():,.2f}–${val_preds['predicted_rate'].max():,.2f}</b>) and validated via "
            f"<i>score.py</i>. For the fixed lane <b>Lexington → Fort Wayne</b> (360 miles, Dry Van, 32,000 lb), daily "
            f"December 2025 rates span <b>${dec_preds['predicted_rate'].min():,.2f}</b> (Dec 7 weekend trough) to "
            f"<b>${dec_preds['predicted_rate'].max():,.2f}</b> (Dec 31 Q4 quarter-end close), capturing both the weekly "
            f"mid-week freight tender cycle (Wed/Thu peaks, Sun/Mon troughs) and the Q4 End-of-Quarter capacity tightenings.",
            body_style,
        ),
        proportional_image(december_chart_path, 6.95),
        Paragraph(
            "Figure 3: Official candidate_december.png produced by score.py for Lexington to Fort Wayne (Dec 1 – Dec 31, 2025).",
            caption_style,
        ),
    ]
    story.append(KeepTogether(dec_block))

    doc.build(story)


def build_docx_report(
    docx_path: Path,
    metrics: dict,
    december_chart_path: Path,
    fig1_path: Path,
    fig2_path: Path,
    val_preds_path: Path,
    dec_preds_path: Path,
) -> None:
    val_preds = pd.read_csv(val_preds_path)
    dec_preds = pd.read_csv(dec_preds_path)

    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.65)
        section.bottom_margin = Inches(0.65)
        section.left_margin = Inches(0.70)
        section.right_margin = Inches(0.70)

    title = doc.add_heading("Freight Rate Prediction Assessment — Technical Report", level=0)
    title.runs[0].font.color.rgb = RGBColor(6, 74, 86)
    sub = doc.add_paragraph(
        "Machine Learning Engineer Assessment | Validation Strategy, Data Hygiene, Hybrid Architecture & December Forecast"
    )
    sub.runs[0].italic = True

    def add_h1(text: str) -> None:
        h = doc.add_heading(text, level=1)
        h.runs[0].font.color.rgb = RGBColor(6, 74, 86)

    add_h1("1. Train/Test Data Audit & Validation Split Methodology")
    doc.add_paragraph(
        "Inspection of data/train_test.csv (48,000 loads, 2025-01-01 to 2025-10-31) versus data/validation.csv "
        "(12,000 loads, 2025-11-01 to 2025-12-31) revealed two critical distribution shifts that invalidate a "
        "standard random 80/20 train/test split:"
    )
    doc.add_paragraph(
        "Strict 2-Month Future Horizon: Validation loads occur strictly after October 31, 2025, pairing a standard "
        "month (November) with an End-of-Quarter Q4 surge month (December). Random splitting leaks same-day macro "
        "market_index values, interpolates secular inflation/trends instead of testing extrapolation, and masks "
        "severe month-to-month sign reversals in quote_signal.",
        style="List Bullet",
    )
    doc.add_paragraph(
        "Spatial Network Expansion (8 Unseen Cities / 12.1% of Validation Loads): Validation introduces 8 unseen "
        "cities (Chicago, Laredo, San Diego, Charlotte, Norfolk, Allentown, Jackson, Knoxville), impacting 1,447 "
        "(12.06%) loads and 1,461 (12.17%) unseen lanes.",
        style="List Bullet",
    )
    doc.add_paragraph(
        "Two-Axis Validation Framework: We implemented (1) 4-Fold Expanding-Window 2-Month Horizon Temporal CV "
        "(Jan-Apr -> May-Jun, Jan-Jun -> Jul-Aug, Jan-Jul -> Aug-Sep, Jan-Aug -> Sep-Oct) and (2) a Spatio-Temporal "
        "Unseen-City Holdout masking 8 geographically diverse cities (Baltimore, Buffalo, Dallas, Fresno, Madison, "
        "New Orleans, Phoenix, Savannah) from Jan-Aug training to measure out-of-time unseen-city accuracy on Sep-Oct."
    )
    doc.add_picture(str(fig1_path), width=Inches(6.6))

    add_h1("2. Data-Quality Issues Identified & Domain Remediation")
    for bullet in [
        "Spurious quote_signal (Dropped): Flips correlation with rate-per-mile across development months (+0.48 in Jan-Mar/Jun/Sep, -0.47 in Apr-May/Jul/Oct, -0.01 in Aug) and becomes pure uncorrelated Gaussian noise in Nov-Dec validation.",
        "Corrupted Training Target Outliers (~1.4% / 677 rows): Random ~0.28x and ~3.5x-5.3x rate corruptions in train_test.csv are removed during training via 1.30 < RPM < 3.80 plus a 4.5-MAD log-residual filter.",
        "Sign-Flipped & Missing Weights: 292 train and 145 validation negative weights (-47,500 to -5,000 lb) are repaired via abs(weight); missing weights (300 train, 165 val) use training median plus missing/cap flags.",
        "Missing Macro market_index: Repaired via same-date batch mean (within-day std = 0.025) with automatic fallback to a leak-free harmonic + day-of-week MarketIndexForecaster fitted strictly on train_test.csv.",
    ]:
        doc.add_paragraph(bullet, style="List Bullet")

    add_h1("3. Hybrid Model Architecture & Validation Benchmarks")
    doc.add_paragraph(
        "Our selected HybridFreightRateModel combines (Stage 1) Structural Log-Rate Ridge Regression over log-distance "
        "B-splines, S-curve payload basis, market_index, equipment x End-of-Quarter (EOQ) surge ramps, and 2D Thin-Plate "
        "Spline (RBFInterpolator) spatial city surfaces (95.4%-97.6% leave-one-city-out R2); (Stage 2) a 5-fold "
        "out-of-fold multi-seed HistGradientBoosting residual ensemble capturing 4D corridor interactions; and "
        "(Stage 3) Empirical Bayes lane shrinkage with Duan's smearing bias correction."
    )

    cv = metrics["expanding_temporal_cv"]
    st = metrics["spatio_temporal_holdout"]
    headers = ["Architecture", "4-Fold CV RMSE", "4-Fold CV MAE", "4-Fold MAPE", "Sep-Oct All RMSE", "8 Unseen Cities RMSE"]
    rows = [
        [
            "Random Forest",
            f"${cv['Random_Forest']['mean']['RMSE']:.2f}",
            f"${cv['Random_Forest']['mean']['MAE']:.2f}",
            f"{cv['Random_Forest']['mean']['MAPE_pct']:.2f}%",
            f"${st['Random_Forest']['all_sep_oct']['RMSE']:.2f}",
            f"${st['Random_Forest']['unseen_cities_only']['RMSE']:.2f}",
        ],
        [
            "HistGradientBoosting",
            f"${cv['HistGradientBoosting']['mean']['RMSE']:.2f}",
            f"${cv['HistGradientBoosting']['mean']['MAE']:.2f}",
            f"{cv['HistGradientBoosting']['mean']['MAPE_pct']:.2f}%",
            f"${st['HistGradientBoosting']['all_sep_oct']['RMSE']:.2f}",
            f"${st['HistGradientBoosting']['unseen_cities_only']['RMSE']:.2f}",
        ],
        [
            "Structural Ridge + TPS + LaneEB",
            f"${cv['Structural_Ridge_TPS_LaneEB']['mean']['RMSE']:.2f}",
            f"${cv['Structural_Ridge_TPS_LaneEB']['mean']['MAE']:.2f}",
            f"{cv['Structural_Ridge_TPS_LaneEB']['mean']['MAPE_pct']:.2f}%",
            f"${st['Structural_Ridge_TPS_LaneEB']['all_sep_oct']['RMSE']:.2f}",
            f"${st['Structural_Ridge_TPS_LaneEB']['unseen_cities_only']['RMSE']:.2f}",
        ],
        [
            "Hybrid Ensemble (Final)",
            f"${cv['Hybrid_Ensemble_Final']['mean']['RMSE']:.2f}",
            f"${cv['Hybrid_Ensemble_Final']['mean']['MAE']:.2f}",
            f"{cv['Hybrid_Ensemble_Final']['mean']['MAPE_pct']:.2f}%",
            f"${st['Hybrid_Ensemble_Final']['all_sep_oct']['RMSE']:.2f}",
            f"${st['Hybrid_Ensemble_Final']['unseen_cities_only']['RMSE']:.2f}",
        ],
    ]
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
    for i, r in enumerate(rows, start=1):
        for j, val in enumerate(r):
            cell = table.rows[i].cells[j]
            cell.text = val
            if i == len(rows):
                cell.paragraphs[0].runs[0].bold = True

    doc.add_paragraph()
    doc.add_picture(str(fig2_path), width=Inches(6.6))

    add_h1("4. Fixed December 2025 Prediction Chart")
    doc.add_paragraph(
        f"Final predictions were generated for all {len(val_preds):,} validation loads "
        f"(mean ${val_preds['predicted_rate'].mean():,.2f}, median ${val_preds['predicted_rate'].median():,.2f}) "
        f"and verified via score.py. On the fixed Lexington -> Fort Wayne lane (360 miles, Dry Van, 32,000 lb), "
        f"predicted December 2025 rates span ${dec_preds['predicted_rate'].min():,.2f} to "
        f"${dec_preds['predicted_rate'].max():,.2f}, reflecting both the weekly mid-week tender wave and the Q4 "
        f"End-of-Quarter shipping surge."
    )
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(str(december_chart_path), width=Inches(6.6))

    doc.save(str(docx_path))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    metrics_path = root / "reports" / "validation_metrics.json"
    metrics = json.loads(metrics_path.read_text())

    fig1, fig2 = generate_diagnostic_charts(
        root / "data" / "train_test.csv",
        root / "data" / "validation.csv",
        metrics,
        root / "reports" / "figures",
    )

    dec_chart = root / "scorer_results" / "candidate_december.png"
    val_preds = root / "validation_predictions.csv"
    dec_preds = root / "data" / "december_chart_inputs.csv"

    pdf_out = root / "reports" / "Spotter_AI_Freight_Rate_Report.pdf"
    docx_out = root / "reports" / "Spotter_AI_Freight_Rate_Report.docx"

    build_pdf_report(pdf_out, metrics, dec_chart, fig1, fig2, val_preds, dec_preds)
    build_docx_report(docx_out, metrics, dec_chart, fig1, fig2, val_preds, dec_preds)
    print(f"Generated PDF report : {pdf_out}")
    print(f"Generated DOCX report: {docx_out}")


if __name__ == "__main__":
    main()
