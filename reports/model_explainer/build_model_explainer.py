"""Build reports/AI_Model_Explained_VI.pdf: what the model is, why it works, where it stops.

Run from the repo root:  python reports/model_explainer/build_model_explainer.py
Numbers about the production model come from reports/validation_metrics.json; data
analysis is recomputed from data/*.csv. Numbers comparing against the f913a36 hybrid
come from reports/compare_baseline_vs_main_evidence (c02_out.txt, c03_*.txt) and are
listed in CROSS_BRANCH below.
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "reports" / "AI_Model_Explained_VI.pdf"
FIG = ROOT / "reports" / "model_explainer" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- fonts & palette
TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", str(TTF / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", str(TTF / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-I", str(TTF / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-M", str(TTF / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-B")

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
S1, S2 = "#257de0", "#f47230"  # categorical slots 1-2 of the reference palette (adjacent pair validated)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "mathtext.fontset": "dejavusans"})

# ---------------------------------------------------------------- inputs
M = json.loads((ROOT / "reports" / "validation_metrics.json").read_text())
INF = json.loads((ROOT / "reports" / "inference_summary.json").read_text())
TR = pd.read_csv(ROOT / "data" / "train_test.csv")
VA = pd.read_csv(ROOT / "data" / "validation.csv")
DEC = pd.read_csv(ROOT / "data" / "december_chart_inputs.csv")

CROSS_BRANCH = {  # reports/compare_baseline_vs_main_evidence/c02_out.txt and c03_*.txt
    "hybrid_fold_rmse": {"F1": 48.93, "F2": 41.14, "F3": 41.07, "F4": 41.46},
    "hybrid_fold_mae": {"F1": 33.53, "F2": 28.43, "F3": 28.51, "F4": 28.60},
    "mae_diff_all": (1.10, 0.86, 1.36), "mae_diff_f2f4": (-0.01, -0.15, 0.12), "mae_diff_f1": (4.42, 3.52, 5.39),
    "mae_diff_unseen": (-0.52, -1.37, 0.34), "dm_f4_p": 0.49,
    "year_cliff_hybrid": -9.57, "year_cliff_refactor": -2.73, "eoq_reset_refactor": -3.11,
    "batch_gap_hybrid_max": 0.77, "refused_hybrid": 2, "refused_refactor": 10, "malformed_cases": 11,
    "allentown_hybrid": "154.67–160.12", "allentown_refactor": "196.83–203.17",
    "envelope_pm10": "20 trên envelope, 19 thiếu mẫu, 0 dưới",
}
NOISE = {"pairs": 454, "sigma_pct": 1.454}  # reports/critique_f913a36_evidence/a05_out.txt (same-lane/day/equipment pairs)

V = M["rolling_origin_cv"]["variants"]["Ridge_TPS_EB_Production"]
FOLDS = {k.split("_")[0]: v for k, v in V["folds"].items()}
POOL = V["pooled_4fold"]
META = M["final_model_meta"]
ABL = M["rolling_origin_cv"]["paired_block_bootstrap_ablation"]
CONF = M["tiered_conformal_90"]
DM_ = M["decision_and_monitoring"]
SP = M["unseen_city_spatial_holdouts"]


def f(x, nd=2):
    return f"{x:,.{nd}f}"


# ---------------------------------------------------------------- data analysis (recomputed)
tr = TR.copy()
tr["dt"] = pd.to_datetime(tr.date)
tr["rpm"] = tr.posted_rate / tr.distance
lo, hi = tr.rpm.quantile([0.01, 0.99])
core = tr[tr.rpm.between(lo, hi)].copy()
core["lr"] = np.log(core.rpm)
eta = {c: core.groupby(c).lr.transform("mean").var(ddof=0) / core.lr.var(ddof=0) for c in ("equipment", "pickup")}
month_lvl = (core.groupby(core.dt.dt.month).lr.mean() - core.lr.mean()) * 100
dow_lvl = (core.groupby(core.dt.dt.dayofweek).lr.mean() - core.lr.mean()) * 100
qs_raw = tr.groupby(tr.dt.dt.month)[["quote_signal", "rpm"]].apply(lambda g: g.quote_signal.corr(g.rpm))
qs_core = core.groupby(core.dt.dt.month)[["quote_signal", "rpm"]].apply(lambda g: g.quote_signal.corr(g.rpm))
dq = pd.DataFrame({
    "train": [TR.weight.isna().mean(), (TR.weight < 0).mean(), TR.market_index.isna().mean()],
    "val": [VA.weight.isna().mean(), (VA.weight < 0).mean(), VA.market_index.isna().mean()]},
    index=["weight thiếu", "weight âm", "market_index thiếu"]) * 100
seen = set(TR.pickup) | set(TR.delivery)
unseen_share = 100 * (~VA.pickup.isin(seen) | ~VA.delivery.isin(seen)).mean()
mi_tr, mi_va = TR.market_index.mean(), VA.market_index.mean()
try:
    from scipy.stats import ks_2samp
    ks = ks_2samp(TR.market_index.dropna(), VA.market_index.dropna()).statistic
except Exception:  # scipy is in the lock file; keep the document buildable without it
    ks = float("nan")
LG = META["label_gate_summary"]


# ---------------------------------------------------------------- figures
def save(fig, name):
    p = FIG / name
    fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def fig_rpm():
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    bins = np.logspace(np.log10(tr.rpm.min()), np.log10(tr.rpm.max()), 140)
    ax.hist(tr.rpm, bins=bins, color=S1, edgecolor="white", linewidth=0.3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.axvspan(LG["min_kept_rpm"], LG["max_kept_rpm"], color=S1, alpha=0.06, lw=0)
    ax.set_xlabel("Giá trên mỗi dặm (USD/mile, thang log)"); ax.set_ylabel("Số chuyến (thang log)")
    ax.text(0.45, 60, "cụm nhãn hỏng\n0.17–0.44×", ha="center", fontsize=8, color=INK2)
    ax.text(8.0, 60, "cụm nhãn hỏng\n2.2–5.4×", ha="center", fontsize=8, color=INK2)
    ax.set_ylim(0.7, 4e4)
    ax.text(2.3, 1.3e4, f"giữ lại {LG['min_kept_rpm']:.2f}–{LG['max_kept_rpm']:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks([0.3, 0.5, 1, 2, 3, 5, 10]); ax.set_xticklabels(["0.3", "0.5", "1", "2", "3", "5", "10"])
    return save(fig, "fig1_rpm.png")


def fig_qs():
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    x = np.arange(1, 11); w = 0.38
    ax.bar(x - w / 2 - 0.01, qs_raw.values, w, color=S2, label="Mọi dòng (còn nhãn hỏng)")
    ax.bar(x + w / 2 + 0.01, qs_core.values, w, color=S1, label="98% dòng lõi")
    ax.axhline(0, color="#9e9e9e", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"T{m}" for m in x]); ax.set_ylim(-1.1, 1.1)
    ax.set_ylabel("Tương quan với RPM"); ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    return save(fig, "fig2_quote_signal.png")


def fig_folds():
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    x = np.arange(4); w = 0.38; keys = ["F1", "F2", "F3", "F4"]
    ax.bar(x - w / 2 - 0.01, [CROSS_BRANCH["hybrid_fold_rmse"][k] for k in keys], w, color=S2, label="Hybrid f913a36 (có HGB)")
    ax.bar(x + w / 2 + 0.01, [FOLDS[k]["RMSE"] for k in keys], w, color=S1, label="Model hiện tại (Ridge + TPS + Lane EB)")
    ax.set_xticks(x); ax.set_xticklabels(["F1: 4 tháng train", "F2: 6 tháng", "F3: 7 tháng", "F4: 8 tháng"])
    ax.set_ylabel("RMSE (USD/chuyến)"); ax.set_ylim(0, 70)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    return save(fig, "fig3_folds.png")


def fig_unseen():
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    names = list(SP.keys()); x = np.arange(len(names)); w = 0.38
    ax.bar(x - w / 2 - 0.01, [SP[n]["without_tps_unseen_only"]["MAPE_pct"] for n in names], w, color=S2, label="Không nội suy TPS")
    ax.bar(x + w / 2 + 0.01, [SP[n]["with_tps_unseen_only"]["MAPE_pct"] for n in names], w, color=S1, label="Có TPS (model hiện tại)")
    ax.set_xticks(x); ax.set_xticklabels(["Bộ 1: trộn địa lý", "Bộ 2: rìa bản đồ", "Bộ 3: trung tâm"])
    ax.set_ylabel("MAPE thành phố mới (%)"); ax.set_ylim(0, 2.6)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    return save(fig, "fig4_unseen.png")


def fig_horizon():
    hb = pd.DataFrame(M["f4_diagnostics"]["horizon_bias_weekly"])
    fig, ax = plt.subplots(figsize=(6.6, 2.1))
    ax.plot(np.arange(1, len(hb) + 1), hb.bias_pct, color=S1, lw=2, marker="o", ms=4)
    ax.axhline(0, color="#9e9e9e", lw=0.8)
    ax.set_xlabel("Tuần kể từ mốc train (fold F4)"); ax.set_ylabel("Bias (%)")
    ax.set_ylim(-0.6, 0.4)
    return save(fig, "fig5_horizon.png")


def fig_dec():
    d = DEC.copy(); d["dt"] = pd.to_datetime(d.date)
    fig, ax = plt.subplots(figsize=(6.6, 2.1))
    ax.plot(d.dt, d.predicted_rate, color=S1, lw=2)
    i_min, i_max = d.predicted_rate.idxmin(), d.predicted_rate.idxmax()
    for i, dx, dy in ((i_min, 22, 2), (i_max, -22, 2)):
        ax.plot(d.dt[i], d.predicted_rate[i], "o", color=S1, ms=5, markeredgecolor="white")
        ax.annotate(f"${d.predicted_rate[i]:.2f}", (d.dt[i], d.predicted_rate[i]), xytext=(dx, dy),
                    textcoords="offset points", ha="center", va="center", fontsize=8, color=INK)
    ticks = pd.date_range("2025-12-01", "2025-12-31", freq="5D")
    ax.set_xticks(ticks); ax.set_xticklabels([t.strftime("%d/%m") for t in ticks])
    one_day = datetime.timedelta(days=1)
    ax.set_xlim(d.dt.min().to_pydatetime() - one_day, d.dt.max().to_pydatetime() + one_day)
    ax.set_ylabel("USD/chuyến")
    return save(fig, "fig6_december.png")


def fig_sales_curve():
    export = (ROOT / "reports/sales_reference.js").read_text().strip()
    desk = json.loads(export.removeprefix("globalThis.salesReference=").removesuffix(";"))
    load = next(row for row in desk["loads"] if row[0] == "TE-000001")
    _, pickup, delivery, equipment, _, day, price, _, lo, hi, cents = load
    dates = pd.to_datetime(desk["dates"])
    curve = np.array(cents) / 100
    idx = dates.get_loc(day)
    p50 = desk["book"]["|".join([pickup, delivery, equipment])]["p50_usd"]
    fig, ax = plt.subplots(figsize=(6.5, 1.9))
    # The band is calibrated with the shipment's own market index, so it holds on the service date only.
    ax.vlines(dates[idx], lo, hi, color="#9cc7ee", lw=5, label="Khoảng dự báo mục tiêu 90% (ngày chạy)")
    ax.plot(dates, curve, color=S1, lw=2, label="Advanced")
    ax.axhline(p50, color="#83501c", ls="--", lw=1.5, label="P50 lịch sử")
    ax.plot(dates[idx], price, "D", color="#153c60", markersize=4)
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(bymonthday=[1, 15]))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d/%m"))
    ax.set_ylabel("USD/chuyến")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.25), ncol=3, frameon=False, fontsize=8)
    return save(fig, "sales_advanced_curve.png")


def formula(tex: str, name: str, size: int = 12) -> Path:
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, f"${tex}$", fontsize=size, color=INK)
    p = FIG / f"eq_{name}.png"
    fig.savefig(p, dpi=260, bbox_inches="tight", pad_inches=0.04, transparent=False, facecolor="white")
    plt.close(fig)
    return p


FIGS = {k: fn() for k, fn in (("rpm", fig_rpm), ("qs", fig_qs), ("folds", fig_folds), ("unseen", fig_unseen),
                               ("horizon", fig_horizon), ("dec", fig_dec))}

EQ = {
    "price": r"\hat{y}_i=\exp(\hat{\eta}_i),\quad \hat{\eta}_i=\beta_0+\mathbf{z}_i^{\top}\boldsymbol{\beta}+u_{o(i)}+v_{d(i)}+\ell_{o(i)d(i)}",
    "std": r"z_{ij}=\dfrac{x_{ij}-\mu_j}{s_j}",
    "ridge": r"(\hat{\beta}_0,\hat{\boldsymbol{\beta}},\hat{u},\hat{v})=\mathrm{argmin}\ \sum_i\left(\log y_i-\eta_i\right)^2+\alpha\left(\|\boldsymbol{\beta}\|^2+\|u\|^2+\|v\|^2\right)",
    "time": r"t_i=\dfrac{\mathrm{date}_i-\mathrm{2025\!-\!01\!-\!01}}{365.25},\quad \sin\dfrac{2\pi\,\mathrm{doy}_i}{365.25},\ \cos\dfrac{2\pi\,\mathrm{doy}_i}{365.25},\quad r_i=\mathbf{1}[m_i\in\{3,6,9,12\}]\,\dfrac{\mathrm{dom}_i-1}{\mathrm{dim}_i-1}",
    "tps": r"u(\mathbf{s})=a_0+\mathbf{a}^{\top}\mathbf{s}+\sum_{j=1}^{C}w_j\,\phi(\|\mathbf{s}-\mathbf{s}_j\|),\quad \phi(r)=r^2\log r,\quad \mathbf{s}=(\mathrm{lat},\ 0.81\cdot\mathrm{lon})",
    "eb": r"\ell_{od}=\dfrac{n_{od}}{n_{od}+k}\,\bar{r}_{od},\qquad k=\dfrac{\hat{\sigma}^2}{\hat{\tau}^2}",
    "anova": r"\hat{\sigma}^2=\mathrm{MS}_W=\dfrac{\sum_g (n_g-1)s_g^2}{N-G},\quad \hat{\tau}^2=\dfrac{\mathrm{MS}_B-\mathrm{MS}_W}{n_0},\quad n_0=\dfrac{N-\sum_g n_g^2/N}{G-1}",
    "eiv": r"x_i=x^{*}_{t(i)}+e_i\ \Rightarrow\ \mathrm{plim}\,\hat{\beta}_{\mathrm{OLS}}=\lambda\beta,\quad \lambda=\dfrac{\mathrm{Var}(x^{*}\,|\,\mathbf{z}_{-x})}{\mathrm{Var}(x^{*}\,|\,\mathbf{z}_{-x})+\mathrm{Var}(e)}<1",
    "gate": r"\rho_i=\log y_i-\hat{g}(\log d_i,\ 1/d_i,\ \mathrm{equip}_i),\quad \zeta_i=\dfrac{|\rho_i-\mathrm{med}(\rho)|}{1.4826\cdot\mathrm{MAD}(\rho)}>6\ \Rightarrow\ \mathrm{quarantine}",
    "metrics": r"\mathrm{WAPE}=\dfrac{\sum_i|\hat{y}_i-y_i|}{\sum_i y_i},\quad \mathrm{score}=100\,(1-\mathrm{WAPE}),\quad \mathrm{bias}=\dfrac{1}{n}\sum_i(\hat{y}_i-y_i)",
    "boot": r"\Delta^{*(b)}=\dfrac{1}{F}\sum_{f=1}^{F}\left[S_f(\hat{y}^{B};\omega^{(b)})-S_f(\hat{y}^{A};\omega^{(b)})\right],\quad \omega^{(b)}\sim\mathrm{Mult}\left(D;\ \frac{1}{D},\dots,\frac{1}{D}\right)",
    "conformal": r"s_i=\left|\log\dfrac{\hat{y}_i}{y_i}\right|,\quad q=s_{(\lceil (n+1)(1-a)\rceil)},\quad [\hat{y}\,e^{-q},\ \hat{y}\,e^{q}],\quad P(y\in\mathrm{band})\geq 1-a",
    "newsvendor": r"q^{*}=\dfrac{c_u}{c_u+c_o},\qquad \mathrm{quote}=\hat{y}\cdot Q_{q^{*}}\left(\dfrac{y}{\hat{y}}\right)",
    "cusum": r"C_t^{+}=\max(0,\ C_{t-1}^{+}+z_t-k),\quad C_t^{-}=\max(0,\ C_{t-1}^{-}-z_t-k),\quad \mathrm{alarm}:\ C_t^{\pm}>h",
}
EQP = {k: formula(v, k) for k, v in EQ.items()}

# ---------------------------------------------------------------- document
ST = {
    "title": ParagraphStyle("t", fontName="DV-B", fontSize=19, leading=24, textColor=INK, spaceAfter=6),
    "sub": ParagraphStyle("s", fontName="DV", fontSize=10.5, leading=15, textColor=INK2, spaceAfter=10),
    "h1": ParagraphStyle("h1", keepWithNext=True, fontName="DV-B", fontSize=14, leading=18, textColor=INK, spaceBefore=10, spaceAfter=6),
    "h2": ParagraphStyle("h2", keepWithNext=True, fontName="DV-B", fontSize=11.5, leading=15, textColor=INK, spaceBefore=8, spaceAfter=4),
    "p": ParagraphStyle("p", fontName="DV", fontSize=9.6, leading=14, textColor=INK, spaceAfter=5, alignment=TA_LEFT),
    "small": ParagraphStyle("sm", fontName="DV", fontSize=8.2, leading=11, textColor=INK2, spaceAfter=4),
    "cell": ParagraphStyle("c", fontName="DV", fontSize=8.4, leading=11, textColor=INK),
    "cellb": ParagraphStyle("cb", fontName="DV-B", fontSize=8.4, leading=11, textColor=INK),
    "box": ParagraphStyle("box", fontName="DV", fontSize=9.6, leading=14, textColor=INK, backColor="#f3f7fd",
                          borderColor="#c9dcf6", borderWidth=0.6, borderPadding=7, spaceBefore=4, spaceAfter=10),
}
W = A4[0] - 4 * cm


def P(t, s="p"):
    return Paragraph(t, ST[s])


def bullets(items):
    return [P(f"• {t}") for t in items]


def table(rows, widths, header=True):
    data = [[P(c, "cellb" if (header and i == 0) else "cell") if isinstance(c, str) else c for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9d9d9")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f2f2f2")))
    t.setStyle(TableStyle(style))
    return t


def img(p, width=W):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(p)).getSize()
    return Image(str(p), width=width, height=width * ih / iw)


def eq(name, width=None):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(EQP[name])).getSize()
    w = min(width or W, iw / 260 * 72 * 0.98)
    return Image(str(EQP[name]), width=w, height=w * ih / iw, hAlign="LEFT")


def caption(t):
    return P(t, "small")


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("DV", 7.5)
    canvas.setFillColor(colors.HexColor(INK2))
    canvas.drawString(2 * cm, 1.2 * cm, "Mô hình giá cước và quyết định của Sales · v2/bid-ask-forecast")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Trang {doc.page}")
    canvas.restoreState()


s = []
fold = FOLDS
f2f4_ref = np.mean([fold[k]["RMSE"] for k in ("F2", "F3", "F4")])
f2f4_hyb = np.mean([CROSS_BRANCH["hybrid_fold_rmse"][k] for k in ("F2", "F3", "F4")])
std_tier = CONF["standard_and_missing"]["tiers"]["standard"]
mis_tier = CONF["standard_and_missing"]["tiers"]["missing_feature"]
uns_tier = CONF["unseen_city_disjoint"]["tiers"]["unseen_city"]
f4c = [r for r in M["f4_diagnostics"]["by_dq_repair_bucket"] if r["segment"] == "clean_inputs"][0]
model_logsd = f4c["log_sd_pct"]
share_above = 100 * max(0.0, 1 - (NOISE["sigma_pct"] / model_logsd) ** 2)

# ---- cover
s += [P("Giá nền và quyết định báo giá", "title"),
      P("Giá thị trường theo chuyến • Quality theo biên lợi nhuận • phê duyệt của Sales", "sub"),
      P("Sales dùng Advanced để so giá chào với thị trường ngày vận chuyển và P50 để so với lịch sử của tuyến. "
        "Khi khách trả giá, Sales thử mức đó với tải và chi phí của chuyến để biết nên nhận, phản giá hay đổi tải. Mục 5 giải một cuộc đàm phán mẫu từ đầu đến cuối.", "box")]
s.append(table([
    ["Câu hỏi", "Trả lời ngắn", "Mục"],
    ["Model là gì?", "Hồi quy Ridge trên log giá với feature chuẩn hoá, hiệu ứng thành phố nội suy bằng TPS, hiệu chỉnh tuyến co theo Empirical Bayes; thêm tầng quyết định (dải conformal, chốt chặn).", "3"],
    ["Dữ liệu nói gì?", "Giá tỷ lệ với quãng đường; 1.4% nhãn hỏng theo bội số; quote_signal là bản sao nhãn; thị trường dịch mức giữa train và kỳ chấm; 12% chuyến đi qua thành phố mới.", "2"],
    ["Bằng chứng nó chạy?", f"Score {POOL['score']:.2f} trên 37.785 lượt chấm ngoài mẫu; ngang hybrid phức tạp khi có ≥ 6 tháng dữ liệu (RMSE F2–F4 ${f2f4_ref:.2f} vs ${f2f4_hyb:.2f}); mọi thành phần có ablation với khoảng tin cậy.", "4–6"],
    ["Giới hạn?", "Phân tán giá giữa chuyến; kém hơn khi chỉ có 4 tháng train; phụ thuộc nguồn market_index; bias trôi theo horizon; chưa có nhãn Nov–Dec.", "7"],
    ["Nợ kỹ thuật?", "Chặn horizon chỉ ở CLI, fallback index yếu, chốt chặn bucket thô, CUSUM chưa hiệu chuẩn, lưới alpha chạm biên, artifact không ổn định byte…", "8"],
], [0.2, 0.7, 0.1]))

# ---- 1 problem
s += [P("1. Bài toán và tiêu chí thành công", "h1"),
      P("Đầu vào của một chuyến: điểm đi, điểm đến (toạ độ), quãng đường <i>d</i> (dặm), loại xe (Dry Van, Reefer, Flatbed), tải trọng, ngày, "
        "và <font name='DV-M'>market_index</font> của thị trường. Cần dự báo <font name='DV-M'>posted_rate</font> <i>y</i> (USD/chuyến). "
        f"Có {len(TR):,} chuyến có nhãn từ 01/01 đến 31/10/2025 và {len(VA):,} chuyến cần dự báo cho 11–12/2025, "
        f"trong đó {unseen_share:.1f}% đi qua 8 thành phố chưa có trong dữ liệu train."),
      P("Ba điều kiện làm bài toán khó: (1) kỳ dự báo nằm hoàn toàn trong tương lai, nên mọi phép kiểm định phải là ngoài mẫu theo thời gian; "
        "(2) có thực thể mới về không gian; (3) dữ liệu có nhãn hỏng và một cột rò rỉ nhãn. Tiêu chí thành công vì vậy không chỉ là sai số "
        "trung bình, mà còn là sai số hệ thống (bias), độ ổn định giữa các kỳ, độ phủ của dải dự báo, và việc giá không bao giờ sai một cách vô lý "
        "khi đầu vào bất thường.")]

# ---- 2 data analysis
s += [P("2. Phân tích dữ liệu", "h1"),
      P("Tất cả số trong mục này được tính lại từ <font name='DV-M'>data/train_test.csv</font> và <font name='DV-M'>data/validation.csv</font>. "
        "Phân tích làm trên giá theo dặm RPM = y/d, vì giá gần tỷ lệ với quãng đường (Spearman RPM với quãng đường: "
        f"{core[['rpm','distance']].corr(method='spearman').iloc[0,1]:.2f})."),
      KeepTogether([P("2.1 Nhãn hỏng theo bội số", "h2"),
      img(FIGS["rpm"]),
      caption(f"Hình 1. Phân phối RPM. {LG['n_quarantined']} chuyến ({LG['quarantine_rate_pct']:.2f}%) nằm thành hai cụm tách khỏi phân phối chính "
              "bằng khoảng trống rỗng; đó là giá bị nhân sai 0.17–0.44× hoặc 2.2–5.4×. RPM hợp lệ nằm trong "
              f"{LG['min_kept_rpm']:.3f}–{LG['max_kept_rpm']:.3f}.")]),
      KeepTogether([P("2.2 quote_signal là bản sao của nhãn", "h2"),
      img(FIGS["qs"]),
      caption("Hình 2. Tương quan theo tháng giữa quote_signal và RPM. Trên mọi dòng chỉ thấy ±0.45–0.49 (trông như 'concept drift'). "
              f"Bỏ 1% mỗi đuôi, tương quan là ±{abs(qs_core.drop(8)).min():.3f}–{abs(qs_core).max():.3f}: quote_signal ≈ RPM hoặc ≈ 4.15 − RPM, "
              f"riêng tháng 8 bị xáo ({qs_core[8]:+.3f}). Đây là rò rỉ nhãn, nên cột này bị chặn khỏi mọi model.")]),
      P("2.3 Cấu trúc giá và dịch chuyển giữa train và kỳ chấm", "h2"),
      table([["Phát hiện", "Số đo", "Hệ quả cho model"],
             ["Loại xe giải thích phương sai log-RPM", f"η² = {eta['equipment']:.3f}", "Biến loại xe và tương tác với cuối quý"],
             ["Thành phố đi giải thích phương sai", f"η² = {eta['pickup']:.3f}", "Hiệu ứng thành phố (u, v) + nội suy cho thành phố mới"],
             ["Mức theo tháng (thô)", f"{month_lvl.min():+.1f}% đến {month_lvl.max():+.1f}%", "Xu hướng liên tục + harmonic năm + market_index"],
             ["Thứ trong tuần", f"{dow_lvl.min():+.2f}% (CN) đến {dow_lvl.max():+.2f}% (T5)", "6 biến chỉ báo thứ"],
             ["market_index train → kỳ chấm", f"trung bình {mi_tr:.3f} → {mi_va:.3f}, KS = {ks:.2f}", "Hệ số phải truyền đúng mức dịch chuyển (EIV, mục 3.5)"],
             ["Tỷ lệ thiếu weight / weight âm / thiếu index", f"{dq.train.iloc[0]:.2f}/{dq.train.iloc[1]:.2f}/{dq.train.iloc[2]:.2f}% → {dq.val.iloc[0]:.2f}/{dq.val.iloc[1]:.2f}/{dq.val.iloc[2]:.2f}%",
              "Cờ thiếu, sửa dấu, nhóm tin cậy riêng cho dải dự báo"],
             ["Chuyến qua thành phố mới", f"{unseen_share:.2f}%", "Nội suy không gian, kiểm định bằng holdout thành phố"],
             ["Nhiễu không giảm được (proxy)", f"σ ≈ {NOISE['sigma_pct']:.2f}% từ {NOISE['pairs']} cặp cùng tuyến, ngày, loại xe", "Giới hạn dưới thực tế của sai số"]],
            [0.36, 0.32, 0.32]),
      caption("Mức theo tháng là hồ sơ thô, còn lẫn ảnh hưởng của market_index và cơ cấu chuyến; model ước lượng các hiệu ứng này đồng thời. "
              "Proxy nhiễu giả định sai số của hai chuyến trong cặp độc lập và cùng phương sai.")]

# ---- 3 model
s += [P("3. Mô hình", "h1"),
      P("3.1 Dạng tổng quát", "h2"),
      P("Model dự báo log giá như tổng các thành phần, rồi trả về giá bằng hàm mũ. Làm việc trên log biến sai số nhân thành cộng và giữ giá luôn dương."),
      eq("price"),
      P("Trong đó <b>z</b> là vector feature đã chuẩn hoá, <i>u</i> và <i>v</i> là hiệu ứng thành phố đi và đến, ℓ là hiệu chỉnh theo tuyến. "
        f"Hệ số smearing bằng {META['smearing_factor']:.1f}: ablation cho thấy nó không cải thiện gì nên không dùng."),
      P("3.2 Feature và chuẩn hoá", "h2"),
      eq("std"),
      P("μ<sub>j</sub> và s<sub>j</sub> chỉ ước lượng trên cửa sổ train. Feature gồm: spline bậc 3 trên log d (6 nút) và 1/d; tải trọng (tuyến tính + ba hàm tanh quanh 25.5k, 30.5k, 35.5k lb) cùng cờ thiếu và cờ chạm trần; "
        "market_index; hướng tuyến (Δlat, 0.81·Δlon); loại xe; thứ trong tuần; và các biến lịch dưới đây. "
        "Chuẩn hoá là bắt buộc vì Ridge dùng một hệ số phạt chung: nếu không, cột có độ lệch chuẩn nhỏ bị triệt tiêu dù có ích."),
      eq("time"),
      P("Xu hướng t là số ngày liên tục, không reset theo năm, nên giá không rơi đột ngột vào 01/01. Harmonic năm và ramp cuối quý r mô tả chu kỳ; "
        "r nhân với loại xe vì phụ phí cuối quý khác nhau giữa Dry Van, Reefer và Flatbed. Số hạng khoảng cách chim bay bị loại khỏi phần tuyến tính "
        "vì đồng tuyến với quãng đường và từng gây lỗi −24% với hai thành phố gần trùng toạ độ."),
      P("3.3 Ước lượng Ridge và chọn α không rò rỉ", "h2"),
      eq("ridge"),
      P(f"α được chọn trong lưới {{0.1, 1, 10, 100}} bằng cách tách thời gian 80/20 <i>bên trong</i> cửa sổ train; MAE nội bộ: "
        + ", ".join(f"α={k}: ${v:.2f}" for k, v in META["inner_alpha_scores"].items())
        + f". α = {META['selected_alpha']}. Hiệu ứng thành phố được trừ trung bình để tách khỏi hệ số chặn."),
      P("3.4 Nội suy hiệu ứng thành phố bằng Thin-Plate Spline", "h2"),
      eq("tps"),
      P("Với thành phố chưa có trong train, u và v được lấy từ mặt TPS fit trên các hiệu ứng đã ước lượng của 64 thành phố (smoothing 0.005). "
        "Hệ số 0.81 ≈ cos(36°) quy đổi kinh độ về cùng thang khoảng cách với vĩ độ ở vĩ độ trung bình của dữ liệu. TPS là nội suy trơn nhất theo "
        "nghĩa cực tiểu năng lượng uốn, nên phù hợp khi giá thay đổi dần theo địa lý."),
      P("3.5 Errors-in-variables cho market_index", "h2"),
      eq("eiv"),
      P("Giá trị index ghi trên từng chuyến dao động quanh mức của ngày (độ lệch chuẩn trong ngày ≈ 0.025). Hồi quy trên giá trị nhiễu làm hệ số bị "
        "suy giảm (λ < 1), nhất là khi các biến lịch đã giải thích phần lớn biến động giữa các ngày. Khi thị trường dịch mức giữa các kỳ "
        f"({mi_tr:.2f} → {mi_va:.2f}), hệ số bị suy giảm truyền thiếu mức dịch chuyển đó. Vì vậy lúc train dùng trung bình index của ngày "
        "(gần x*), còn lúc phục vụ chỉ dùng giá trị của chính dòng, để cùng một chuyến luôn có cùng giá dù gọi lẻ hay theo lô. Ablation: bỏ EIV làm MAE tăng "
        f"${ABL['Ablation_No_EIV_Denoise']['mae_diff_alt_minus_prod']['point']:.2f} "
        f"[{ABL['Ablation_No_EIV_Denoise']['mae_diff_alt_minus_prod']['lo']:.2f}, {ABL['Ablation_No_EIV_Denoise']['mae_diff_alt_minus_prod']['hi']:.2f}]."),
      P("3.6 Hiệu chỉnh tuyến bằng Empirical Bayes", "h2"),
      eq("eb"), eq("anova"),
      P(f"r̄ là trung bình residual ngoài fold (5-fold) của tuyến o→d. k ước lượng bằng phương pháp moment của ANOVA một chiều trên {int(META['lane_variance_components']['n_groups']):,} tuyến: "
        f"σ̂² = {META['lane_variance_components']['sigma2']:.6f}, τ̂² = {META['lane_variance_components']['tau2']:.6f}, k = {META['estimated_lane_k']:.2f}. "
        "Tuyến có 1 chuyến nhận 30% mức chênh của nó, tuyến có 20 chuyến nhận 90%. Đây là ước lượng James–Stein/BLUP: nó tối thiểu sai số bình phương kỳ vọng "
        f"khi hiệu ứng tuyến được coi là ngẫu nhiên. Kiểm tra hiệu chuẩn ngoài mẫu: hệ số góc {M['rolling_origin_cv']['f4_eb_calibration_slope']['slope']:.3f} (lý tưởng là 1)."),
      P("3.7 Cổng nhãn huấn luyện", "h2"),
      eq("gate"),
      P(f"Baseline ĝ fit trên 96% dòng lõi; ngưỡng 6 MAD tách {LG['n_quarantined']} nhãn hỏng (trùng hoàn toàn với dải RPM tuyệt đối cũ: "
        f"{LG['shadow_agreement_with_abs_rpm']['both_flagged']} cùng gắn cờ, 0 lệch). Khác với ngưỡng RPM tuyệt đối, ngưỡng tương đối không xoá dữ liệu thật khi thị "
        "trường tăng giá. Các dòng bị loại được ghi vào <font name='DV-M'>reports/label_quarantine.csv</font> kèm mã quy tắc."),
      P("3.8 Hợp đồng đầu vào khi phục vụ", "h2"),
      P("Trước khi vào model, mỗi dòng qua kiểm tra: ngày hợp lệ, loại xe trong danh mục, quãng đường > 0, toạ độ hợp lệ, tải trọng và index trong khoảng hợp lý. "
        "Dòng vi phạm bị từ chối kèm mã lý do; các dòng khác trong lô vẫn có giá. Thiếu weight hoặc index thì được điền và gắn cờ, và rơi vào nhóm tin cậy riêng.")]

# ---- 4 statistics & validation
abl_rows = [["Biến thể (so với model)", "ΔMAE (USD)", "95% CI", "Quyết định"]]
for k, name, dec in (("Ablation_No_EIV_Denoise", "Bỏ EIV khi train", "Giữ EIV"),
                     ("Ablation_No_Lane_EB", "Bỏ Lane EB", "Giữ Lane EB"),
                     ("Ablation_No_Harmonics", "Bỏ harmonic năm", "Giữ harmonic"),
                     ("Ablation_With_Smearing", "Thêm smearing", "Không dùng"),
                     ("Ablation_Add_HGB_Residual", "Thêm tầng HGB residual", "Không dùng: lợi < 0.01% giá, mất tất định và giải thích")):
    r = ABL[k]["mae_diff_alt_minus_prod"]
    abl_rows.append([name, f"{r['point']:+.2f}", f"[{r['lo']:+.2f}, {r['hi']:+.2f}]", dec])

s += [P("4. Kiểm định thống kê", "h1"),
      P("4.1 Thiết kế", "h2"),
      P("Bốn fold mở rộng theo thời gian: train đến hết tháng 4, 6, 7, 8; mỗi fold chấm hai tháng kế tiếp, giống khoảng cách giữa dữ liệu train và kỳ cần dự báo. "
        "Tập test là các chuyến có nhãn hợp lệ (37,785 chuyến). Thành phố mới được kiểm định bằng ba bộ 8 thành phố rời nhau, trong đó một bộ nằm ở rìa bản đồ. "
        "Mọi lựa chọn siêu tham số diễn ra bên trong cửa sổ train."),
      P("4.2 Metric", "h2"), eq("metrics"),
      P("Bias đi kèm MAE: khi |bias| gần bằng MAE, lỗi là một mức lệch chung chứ không phải nhiễu. Tỷ lệ chuyến lệch ≤ 5% trả lời câu hỏi theo từng chuyến, "
        "còn WAPE trả lời theo tổng giá trị."),
      P("4.3 Khoảng tin cậy: bootstrap ghép cặp theo khối ngày", "h2"), eq("boot"),
      P("Các chuyến cùng ngày chịu chung điều kiện thị trường, nên đơn vị lấy mẫu lại là ngày (D = 184 ngày), ghép cặp theo chuyến giữa hai model, "
        "2,000 lần. Khi các fold chồng lịch, mỗi ngày có <i>một</i> trọng số dùng chung cho mọi fold chứa nó; nếu không, các fold trông như độc lập và khoảng tin cậy hẹp giả."),
      P("4.4 Kết quả theo fold", "h2"),
      table([["Fold", "n", "MAE", "RMSE", "Bias", "MAPE", "Score", "Lệch ≤ 5%"]]
            + [[k, f"{v['n']:,}", f"${v['MAE']:.2f}", f"${v['RMSE']:.2f}", f"{v['bias_pct']:+.2f}%", f"{v['MAPE_pct']:.2f}%", f"{v['score']:.2f}", f"{v['within_5pct']:.2f}%"]
               for k, v in FOLDS.items()]
            + [["Gộp 4 fold", f"{POOL['n']:,}", f"${POOL['MAE']:.2f}", f"${POOL['RMSE']:.2f}", f"{POOL['bias_pct']:+.2f}%", f"{POOL['MAPE_pct']:.2f}%", f"{POOL['score']:.2f}", f"{POOL['within_5pct']:.2f}%"]],
            [0.16, 0.1, 0.11, 0.11, 0.11, 0.11, 0.11, 0.19]),
      Spacer(1, 6),
      KeepTogether([img(FIGS["folds"]),
      caption(f"Hình 3. RMSE theo fold, cùng 37,785 dòng, so với hybrid có tầng HGB của f913a36. Từ 6 tháng train trở lên hai model ngang nhau "
              f"(RMSE trung bình F2–F4 ${f2f4_ref:.2f} so với ${f2f4_hyb:.2f}; chênh MAE {CROSS_BRANCH['mae_diff_f2f4'][0]:+.2f} "
              f"[{CROSS_BRANCH['mae_diff_f2f4'][1]:+.2f}, {CROSS_BRANCH['mae_diff_f2f4'][2]:+.2f}]; DM-HLN trên F4 p = {CROSS_BRANCH['dm_f4_p']:.2f}). "
              f"Với 4 tháng train (F1), model hiện tại kém rõ: MAE {CROSS_BRANCH['mae_diff_f1'][0]:+.2f} [{CROSS_BRANCH['mae_diff_f1'][1]:+.2f}, {CROSS_BRANCH['mae_diff_f1'][2]:+.2f}].")]),
      KeepTogether([P("4.5 Thành phố mới", "h2"),
      img(FIGS["unseen"]),
      caption("Hình 4. MAPE trên các chuyến đi qua 8 thành phố bị giấu khỏi train, ba bộ rời nhau. TPS giảm sai số từ "
              f"{min(SP[n]['without_tps_unseen_only']['MAPE_pct'] for n in SP):.2f}–{max(SP[n]['without_tps_unseen_only']['MAPE_pct'] for n in SP):.2f}% xuống "
              f"{min(SP[n]['with_tps_unseen_only']['MAPE_pct'] for n in SP):.2f}–{max(SP[n]['with_tps_unseen_only']['MAPE_pct'] for n in SP):.2f}%, "
              "gần mức của thành phố đã thấy (≈ 1.2%).")]),
      P("4.6 Ablation: mỗi thành phần phải tự chứng minh", "h2"),
      table(abl_rows, [0.3, 0.14, 0.2, 0.36]),
      caption("Chênh lệch dương nghĩa là biến thể kém hơn model. Khoảng tin cậy 95% từ bootstrap ghép cặp theo ngày dùng chung trọng số giữa các fold.")]

# ---- 5 decision layer
pol = DM_["quantile_quote_policy_f4"]
s += [P("5. Từ giá đăng đến quyết định nhận chuyến", "h1"),
      P("Sales có hai câu hỏi trước khi nhận đơn. Giá đưa ra cao hay thấp so với thị trường ngày chạy? Nếu hai bên chốt mức ấy, chuyến còn lãi bao nhiêu? Model dự báo giá đăng để trả lời câu đầu. Câu sau cần giá đàm phán, khấu trừ và chi phí."),
      table([["Mức giá", "Nguồn và ý nghĩa đối với Sales"],
             ["P50 lịch sử (H)", "Trung vị giá đăng đã qua kiểm tra, cùng chiều tuyến và loại xe từ tháng 1 đến tháng 10/2025. Với tập này, H cố định. P49 và P51 là hai phân vị sát H. Khi thiếu nhóm, mốc lịch sử để trống."],
             ["Advanced (Gₜ)", "Giá đăng model ước lượng cho chuyến ở ngày t. Đường theo ngày giữ nguyên đặc điểm chuyến và chỉ số thị trường nếu đã có. Khi thiếu chỉ số, model ước lượng nó theo ngày."],
             ["Ask (A) và bid (B)", "Ask là giá Sales chào bán dịch vụ. Bid là giá khách trả cho cùng chuyến, cùng tải và điều kiện. A − B là khoảng cách hai bên còn phải đàm phán."],
             ["Giá chốt (P) và NET (N)", "Khi hai bên đã thống nhất P, lấy N = P − D với D là khoản giảm trừ doanh thu. Trước khi chốt, thử P = A hoặc P = B để tính NET giả định. Chi phí mua vận tải thuộc giá vốn."]],
            [0.25, 0.75]),
      P("Với Gₜ dương, markdown theo ngày = 100 × (1 − P/Gₜ). Để giảm r% từ Advanced, đặt ask A = Gₜ × (1 − r/100). Mốc lịch sử cho phép tính thêm 100 × (1 − P/H). Khi chỉ kéo ask, cả H và Gₜ vẫn cố định."),
      P("Qua 33.698 lượt chấm ngoài mẫu có cả hai mốc, MAPE của model là 1,29% và của P50 là 4,50%. Đó là sai số dự báo giá đăng. Lịch sử hiện có giá đăng đến 31/10/2025. Các chuyến tháng 11–12 chỉ có đầu vào để dự báo."),
      P("Một cuộc đàm phán trên tuyến Baton Rouge → Mobile", "h2"),
      P("TE-000001 chạy ngày 01/11/2025 bằng xe Flatbed, tải 19.958 lb. Năm chuyến lịch sử cho P50 bằng 946,26 USD. Advanced ngày chạy là 855,16 USD với khoảng dự báo mục tiêu 90% từ 834,61 đến 876,22 USD."),
      img(fig_sales_curve()),
      caption("Hình thoi đánh dấu ngày chạy của TE-000001. Các ngày còn lại là kịch bản đổi ngày của cùng chuyến, giữ nguyên chỉ số thị trường của chuyến. Thanh xanh là khoảng dự báo mục tiêu 90% của ngày chạy; các ngày khác chưa có khoảng được hiệu chuẩn."),
      P("Giả định đàm phán", "h2"),
      P("Sales chào 900 USD, khách trả 850 USD. Giả sử khấu trừ D = 20 USD, chi phí cố định F = 550 USD và chi phí tải v = 15 USD/1.000 lb. Ở tải w = 19.958 lb, giá vốn C(w) = F + vw/1.000 = 849,37 USD. Các giá đàm phán và chi phí này dùng để minh họa."),
      table([["Nếu chốt ở mức", "Giá P", "Markdown so Advanced", "NET", "Lãi gộp", "Biên gộp"],
             ["P50 lịch sử", "946,26", "−10,65%", "926,26", "+76,89", "+8,30%"],
             ["Advanced", "855,16", "0,00%", "835,16", "−14,21", "−1,70%"],
             ["Ask của Sales", "900,00", "−5,24%", "880,00", "+30,63", "+3,48%"],
             ["Bid của khách", "850,00", "+0,60%", "830,00", "−19,37", "−2,33%"],
             ["Phản giá đủ 10%", "963,75", "−12,70%", "943,75", "+94,38", "+10,00%"]],
            [0.23, 0.13, 0.19, 0.14, 0.15, 0.16]),
      caption("Đơn vị tiền là USD/chuyến. Lãi gộp = N − C(w). Biên gộp = 100 × (N − C(w))/N khi N dương. Bảng có thể tái hiện bằng cách lần lượt nhập các mức giá vào ô ask mô phỏng."),
      P("Ask 900 thấp hơn P50 4,89% nhưng cao hơn Advanced 5,24%. Nếu nhận bid 850, chênh lệch đàm phán 50 USD làm NET và lãi cùng giảm 50 USD do tải, khấu trừ và chi phí giữ nguyên. Bid nằm trong dải dự báo giá đăng mà chuyến vẫn lỗ 19,37 USD.", "box"),
      P("Ba cách xử lý bid 850 USD", "h2"),
      P("Giữ tải và chi phí. Giá hòa vốn là D + C = 869,37 USD. Muốn biên m = 10%, phản giá tối thiểu D + C/(1 − m) = 963,75 USD sau khi làm tròn lên cent. Giá này cao hơn ask ban đầu 63,75 USD. Khả năng khách chấp nhận còn phụ thuộc đàm phán."),
      P("Giữ bid và tải. Ngân sách chi phí là (1 − m)N = 747 USD. Cần thương lượng giảm chi phí ít nhất 102,37 USD để giữ biên 10%."),
      P("Giữ bid và đơn giá chi phí. Với cùng giá trọn chuyến và xe đủ tải, tải tối đa là phần nguyên của 1.000 × (747 − 550)/15, tức 13.133 lb. Nếu khách yêu cầu đủ 19.958 lb thì cần thỏa thuận lại giá, chi phí hoặc phương án vận chuyển."),
      P("Phạm vi giải quyết", "h2"),
      P("Bàn Sales dự báo giá đăng, tính markdown, NET, biên và tải có lãi theo kịch bản. Bảng ngày hoặc tuần chỉ cộng các chuyến Sales đã ghi trong phiên. Biên kỳ bằng tổng lãi chia tổng NET khi tổng NET dương. Khi một mã chuyến được ghi lại, bảng dùng kịch bản mới nhất."),
      P("Hiện Sales thử bid bằng cách nhập vào ô ask mô phỏng. Để xác định lãi thực hiện, cần ghi giá chốt, khấu trừ và chi phí thực tế. Dự báo bid/ask 1–30 ngày ở V2 chờ nhật ký từng lần báo giá có thời điểm, bên đưa giá, điều kiện tải, kết quả thắng/thua và giá chốt."),
      P("Quality của giá Sales", "h2"),
      P("Lệnh predict.py nhận snapshot JSON qua --sales-market. Với mỗi chuyến, predict_quotes lấy trung vị USD/chuyến qua gate trên cùng tuyến có hướng và loại xe "
        "làm P50. Thiếu nhóm thì chuyển duyệt. Giá bán thuần p do Sales cung cấp. Thiếu giá thì để trống giá chào và Quality. "
        "Khi thiếu báo cáo, trạng thái REVIEW ghi lý do và Quality để trống."),
      P("Với sự kiện cùng nhóm, mỗi kết quả đã về có trọng số w = 2^(−tuổi/H). Từ prior Beta(1,1), "
        "q = (1 + Σw·z)/(2 + Σw), với z bằng 1 khi sự kiện xảy ra. H là số ngày bán rã. "
        "Hệ thống loại sự kiện hiện tại và kết quả biết sau thời điểm báo giá. Báo cáo hết hạn cần duyệt lại."),
      P("Chi phí thường và chi phí khi có sự kiện được biểu diễn bằng các cặp (USD, xác suất). "
        "Với biên tối thiểu m, Quality = 100 × [(1−q) F₀((1−m)p) + q F₁((1−m)p)]. "
        "Giá sàn là phân vị 95% của chi phí hỗn hợp chia (1−m), làm tròn lên cent. K sàn = giá sàn / P50."),
      P("Ví dụ sales_market.json có một case âm cách 30 ngày, H = 30. Trọng số 0,5 cho q = 40%. "
        "Ở giá 1.000 USD, margin 10%, chi phí 900 hoặc 1.050 USD, Quality = 60%. "
        "Giá sàn 1.166,67 USD. Sales có thể giữ giá và thương lượng lại chi phí, tăng giá hoặc xin duyệt.", "box"),
      P("MARGIN_PASS yêu cầu Q ≥ 95% và cả giá nền lẫn giá chào qua envelope. Quyết định xuất hiện trong bảng CSV. "
        "Dữ liệu lịch sử hiện chỉ có giá đăng. Xác suất đạt margin và ảnh hưởng đến tỷ lệ thắng đơn cần kiểm định khi có chi phí và kết quả chốt thực tế."),
      P("Với chi phí tải dương, dashboard làm tròn chi phí lên cent, ngân sách xuống cent và giới hạn tải tối đa ở sức chở xe. Với chi phí tải bằng 0, có thể nhận tới sức chở nếu ngân sách đủ trả chi phí cố định. Khi biên yêu cầu bằng 0, phương án có lãi phải còn ít nhất một cent."),
      P("5.1 Dải dự báo conformal theo nhóm tin cậy", "h2"), eq("conformal"),
      P("Đảm bảo độ phủ ≥ 1 − a chỉ đúng khi dữ liệu kiểm tra đổi chỗ được với dữ liệu hiệu chuẩn; dưới drift thời gian, độ phủ phải được đo lại. "
        "Hiệu chuẩn và kiểm tra rời nhau về mã chuyến, ngày và thành phố."),
      table([["Nhóm", "Nửa độ rộng 90%", "Độ phủ đo được", "n hiệu chuẩn / kiểm tra", "Đủ 200 nhãn kiểm tra?"],
             ["Chuẩn", f"±{std_tier['half_width_pct']:.2f}%", f"{100*std_tier['test_coverage']:.1f}%", f"{std_tier['n_cal']:,} / {std_tier['n_test']:,}", "Có"],
             ["Thành phố mới", f"±{uns_tier['half_width_pct']:.2f}%", f"{100*uns_tier['test_coverage']:.1f}%", f"{uns_tier['n_cal']} / {uns_tier['n_test']}", "Có"],
             ["Thiếu feature", f"±{mis_tier['half_width_pct']:.2f}%", f"{100*mis_tier['test_coverage']:.1f}%", f"{mis_tier['n_cal']} / {mis_tier['n_test']}", "Chưa: dưới 200 nhãn kiểm tra"]],
            [0.2, 0.17, 0.17, 0.23, 0.23]),
      P("5.2 Chọn mức giá chào theo chi phí bất đối xứng", "h2"), eq("newsvendor"),
      P("c<sub>u</sub> là chi phí khi chào thấp hơn thị trường, c<sub>o</sub> khi chào cao hơn. Chi phí bằng nhau cho trung vị của phân phối dự báo có điều kiện. P50 hiển thị trên bàn Sales được tính riêng từ giá đăng lịch sử của tuyến và loại xe."),
      table([["Phân vị", "Hệ số nhân", "Tăng giá", "Thị trường cao hơn giá chào", "Hụt TB / thừa TB (USD)"]]
            + [[f"P{int(r['quantile']*100)}", f"{r['multiplier']:.4f}", f"{r['uplift_pct']:+.2f}%", f"{r['market_exceeds_quote_pct']:.1f}%",
                f"{r['mean_shortfall_usd']:.2f} / {r['mean_overage_usd']:.2f}"] for r in pol],
            [0.13, 0.17, 0.15, 0.27, 0.28]),
      P("5.3 Chốt chặn và hiệu chỉnh mức", "h2"),
      P("Giá dự báo được so với envelope RPM lịch sử của các chuyến tương đương; ngoài envelope hoặc thiếu mẫu so sánh thì chuyển người duyệt. "
        "Khi nhãn quay về, nhân dự báo với exp của trung bình log(y/ŷ) của 7 ngày gần nhất: trên F4, MAE "
        f"${DM_['online_7d_recalibration_f4']['uncalibrated']['MAE']:.2f} → ${DM_['online_7d_recalibration_f4']['lag_1d']['MAE']:.2f} (nhãn trễ 1 ngày)."),
      P("5.4 Giám sát", "h2"), eq("cusum"),
      P("z<sub>t</sub> là sai số log trung bình theo ngày chia cho σ. k và h nên được chọn từ một giai đoạn ổn định và mức lệch kinh doanh muốn bắt "
        "(ví dụ 0.5%), không lấy σ từ chính chuỗi đang giám sát (xem tech debt).")]

# ---- 6 why it works
s += [P("6. Vì sao model giải quyết được bài toán", "h1"),
      P("Mỗi khó khăn của bài toán có một cơ chế tương ứng trong model và một phép đo cho thấy cơ chế đó có tác dụng."),
      table([["Khó khăn", "Cơ chế", "Bằng chứng"],
             ["Dự báo hai tháng vào tương lai", "Xu hướng liên tục, harmonic, ramp cuối quý, market_index", f"Score {fold['F2']['score']:.2f}–{fold['F3']['score']:.2f} ở F2–F4; bias {min(fold[k]['bias_pct'] for k in ('F2','F3','F4')):+.2f}% đến {max(fold[k]['bias_pct'] for k in ('F2','F3','F4')):+.2f}%"],
             ["Thị trường dịch mức giữa các kỳ", "EIV: hệ số index không bị suy giảm", f"Bỏ EIV: MAE +${ABL['Ablation_No_EIV_Denoise']['mae_diff_alt_minus_prod']['point']:.2f}"],
             ["Thành phố chưa từng thấy", "Hiệu ứng thành phố + nội suy TPS", "MAPE 1.39–1.43% so với 1.88–2.14% khi không nội suy"],
             ["Tuyến thưa dữ liệu", "Lane EB, k ước lượng từ dữ liệu", f"Bỏ Lane EB: MAE +${ABL['Ablation_No_Lane_EB']['mae_diff_alt_minus_prod']['point']:.2f}; hệ số hiệu chuẩn {M['rolling_origin_cv']['f4_eb_calibration_slope']['slope']:.2f}"],
             ["1.4% nhãn hỏng", "Cổng 6-MAD tương đối, cách ly có mã", f"{LG['n_quarantined']} dòng bị loại; RPM hợp lệ {LG['min_kept_rpm']:.2f}–{LG['max_kept_rpm']:.2f} giữ nguyên"],
             ["Cột rò rỉ nhãn", "Chặn quote_signal", "|r| ≈ 0.997 trên dòng lõi (Hình 2)"],
             ["Gần mức nhiễu", "Model đơn giản, đủ cấu trúc", f"Độ lệch chuẩn sai số log trên F4 {model_logsd:.2f}% so với proxy nhiễu {NOISE['sigma_pct']:.2f}%: ước lượng thô (hai mẫu khác nhau) cho thấy khoảng {share_above:.0f}% phương sai sai số nằm trên mức nhiễu"],
             ["Giá vô lý khi đầu vào lạ", "Hợp đồng đầu vào, suy luận theo từng dòng", f"Từ chối {CROSS_BRANCH['refused_refactor']}/{CROSS_BRANCH['malformed_cases']} ca lỗi (bản trước: {CROSS_BRANCH['refused_hybrid']}); gọi lẻ = gọi lô; giao năm {CROSS_BRANCH['year_cliff_refactor']:+.2f}% (bản trước {CROSS_BRANCH['year_cliff_hybrid']:+.2f}%)"],
             ["Ra quyết định có bất định", "Dải conformal theo nhóm, chính sách phân vị", f"Độ phủ 90% thực đo: {100*std_tier['test_coverage']:.1f}% (chuẩn), {100*uns_tier['test_coverage']:.1f}% (thành phố mới)"],
             ["Tái lập và vận hành", "Lock file, manifest, 7 test bất biến", "Chạy lại trên bản sao sạch cho dự báo trùng từng byte"]],
            [0.24, 0.31, 0.45]),
      Spacer(1, 6), KeepTogether([img(FIGS["dec"]),
      caption(f"Hình 5. Dự báo cố định tháng 12 (Lexington → Fort Wayne, Dry Van, 360 dặm, 32,000 lb): đỉnh giữa tuần và mức tăng cuối quý; "
              f"${DEC.predicted_rate.min():.2f} → ${DEC.predicted_rate.max():.2f}.")])]

# ---- 7 limits
hb = pd.DataFrame(M["f4_diagnostics"]["horizon_bias_weekly"])
hb_early, hb_late = hb.bias_pct.iloc[:4].mean(), hb.bias_pct.iloc[4:].mean()
fb = DM_["mi_fallback_multi_cutoff_on_labels"]
s += [P("7. Vì sao không phải 'tuyệt đối': giới hạn đã đo", "h1"),
      P("Một model dự báo chỉ có thể đúng trong phạm vi bằng chứng của nó. Các giới hạn dưới đây là đo được, không phải phỏng đoán."),
      table([["Giới hạn", "Số đo", "Hệ quả / cách xử lý"],
             ["Nhiễu không giảm được", f"σ ≈ {NOISE['sigma_pct']:.2f}% mỗi chuyến; lệch ≤ 5% là {POOL['within_5pct']:.2f}%, không phải 100%", "Báo giá luôn kèm dải; không kỳ vọng sai số về 0"],
             ["Chưa có nhãn tháng 11–12", "Mọi số đo trên 01–10/2025", "Kết luận cho kỳ chấm là ngoại suy từ backtest"],
             ["Lịch sử ngắn", f"F1 (4 tháng): MAE {CROSS_BRANCH['mae_diff_f1'][0]:+.2f} so với hybrid; lệch ≤ 5% {fold['F1']['within_5pct']:.2f}%", "Nguyên nhân chưa xác định; cần đo lại khi train lại sau đứt gãy dữ liệu"],
             ["Bias trôi theo horizon", f"F4: trung bình {('≈ 0' if abs(hb_early) < 0.005 else format(hb_early, '+.2f'))}% ở tuần 1–4 (dao động ±0.2%), {hb_late:+.2f}% ở tuần 5–9", "Hiệu chỉnh mức từ nhãn quay về"],
             ["Phụ thuộc nguồn market_index", "Chỉ dùng bộ dự báo dự phòng: score " + ", ".join(f"{k.split('_')[0]} {v['fallback_mi_forecaster_only']['score']:.2f}" for k, v in fb.items() if isinstance(v, dict) and 'fallback_mi_forecaster_only' in v), "Snapshot D−1 có phiên bản thay cho bộ dự báo lịch"],
             ["Dải cho nhóm thiếu feature", f"Độ phủ {100*mis_tier['test_coverage']:.1f}% với {mis_tier['n_test']} nhãn kiểm tra", "Chưa dùng để duyệt tự động"],
             ["Ngoại suy", "Xu hướng tuyến tính; phụ phí cuối quý 4 suy từ Q1–Q3; Laredo nằm ngoài bao lồi thành phố train", "Giới hạn horizon trong manifest; chốt chặn envelope"],
             ["Dữ liệu tổng hợp", "Quy luật của bộ assessment có thể sạch hơn dữ liệu thật", "Cần đối chiếu với giá giao dịch thật"]],
            [0.22, 0.4, 0.38]),
      Spacer(1, 6), KeepTogether([img(FIGS["horizon"]),
      caption("Hình 6. Bias theo tuần kể từ mốc train trên F4: dao động trong khoảng ±0.2% ở bốn tuần đầu, rồi lệch ổn định −0.3% đến −0.4% từ tuần 5. Mức lệch này cộng dồn trên cả sổ giá, "
              "nên cần hiệu chỉnh mức thay vì tin rằng sai số trung bình nhỏ là đủ.")])]

# ---- 8 tech debt
s += [P("8. Tech debt", "h1"),
      table([["Ưu tiên", "Nợ", "Rủi ro", "Việc cần làm"],
             ["P1", "Kiểm tra horizon chỉ ở predict.py", "Gọi model.predict trực tiếp vẫn định giá năm 2027 (+25%)", "Đưa kiểm tra vào contracts hoặc model"],
             ["P1", "Fallback market_index bằng bộ dự báo lịch", "Mất nguồn: score F1 91.24, F4 97.24; 68 dòng thiếu index trên F4 lệch −2.70%", "Snapshot D−1 có phiên bản, cảnh báo khi mất nguồn"],
             ["P1", "Chốt chặn theo bucket quãng đường thô", f"Báo 0 cờ; lân cận ±10% cho {CROSS_BRANCH['envelope_pm10']}", "Dùng lân cận theo tỷ lệ hoặc báo cả hai"],
             ["P1", "CUSUM lấy σ từ chính chuỗi giám sát, k = 0.5σ", "28/61 ngày báo động, không gắn với dung sai kinh doanh", "Hiệu chuẩn trên giai đoạn ổn định với δ = 0.5%"],
             ["P1", "Điểm yếu khi lịch sử ngắn chưa rõ nguyên nhân", "Train lại sau đứt gãy có thể kém hơn bản trước", "Điều tra F1; cân nhắc HGB tuỳ chọn hoặc tăng co"],
             ["P2", "α chạm biên dưới của lưới (0.1)", "Tối ưu có thể nằm ngoài lưới", "Mở rộng lưới xuống 0.01, 0.03"],
             ["P2", "Chọn α bằng một lần tách 80/20", "Phụ thuộc một cửa sổ", "Nhiều mốc cắt bên trong"],
             ["P2", "Artifact .joblib không ổn định theo byte", "Hash manifest đổi mỗi lần train dù dự báo y hệt", "So tái lập bằng dự báo; lưu tham số dạng ổn định"],
             ["P2", "Hai cổng dữ liệu song song (contracts.py và data_quality.py)", "Quy tắc có thể lệch nhau", "Gộp gate replay vào contracts"],
             ["P2", "Nhánh code HGB tuỳ chọn còn trong model.py", "Tăng bề mặt bảo trì", "Tách hoặc xoá nếu không dùng"],
             ["P2", "src/fstats.py là bản copy của skill", "Hai bản lệch nhau theo thời gian", "Ghi phiên bản nguồn hoặc đóng gói riêng"],
             ["P2", "Script bằng chứng so sánh phụ thuộc ~/.claude/skills; a09 chỉ chạy trên main", "Không tái lập được trên máy khác", "Vendor helper vào thư mục bằng chứng"],
             ["P3", "Tên file hybrid_architecture_dashmotion.html", "Gây hiểu nhầm về kiến trúc", "Đổi tên kèm cập nhật link"],
             ["P3", "Thay đổi ở nhánh baseline chưa commit", "Mất việc nếu dọn cây làm việc", "Review rồi commit"]],
            [0.08, 0.3, 0.33, 0.29])]

# ---- appendix
s += [KeepTogether([P("Phụ lục. Tái lập và nguồn số liệu", "h1"),
      P("Môi trường: Python 3.13, <font name='DV-M'>pip install -r requirements.lock</font>. Lệnh: "
        "<font name='DV-M'>python train.py --validate</font>, <font name='DV-M'>python predict.py</font>, <font name='DV-M'>python tests/test_invariants.py</font>, "
        "<font name='DV-M'>python reports/model_explainer/build_model_explainer.py</font>.")]),
      P("Nguồn: <font name='DV-M'>reports/validation_metrics.json</font> (mọi số của model), <font name='DV-M'>data/*.csv</font> (phân tích dữ liệu), "
        "<font name='DV-M'>reports/compare_baseline_vs_main_evidence/</font> (so với hybrid f913a36, kiểm tra phục vụ), "
        "<font name='DV-M'>reports/critique_f913a36_evidence/a05_out.txt</font> (proxy nhiễu). Thời gian fit là của một lần chạy trên máy thử nghiệm."),
      P("Đối chiếu mục 5 với báo cáo validation_pricing_decisions.csv (giá của TE-000001), sales_reference.js (đường theo ngày), review_v2_evidence/v01_out.txt (so sánh ngoài mẫu) và sales_economics.js (công thức đàm phán). Các tệp này nằm trong thư mục reports.", "small"),
      P("Tài liệu tham khảo: Hyndman & Athanasopoulos, <i>Forecasting: Principles and Practice</i> (đánh giá ngoài mẫu); Hoerl & Kennard (1970) Ridge regression; "
        "Duchon (1977), Wahba (1990) thin-plate splines; Efron & Morris (1975) Empirical Bayes; Fuller (1987) <i>Measurement Error Models</i>; "
        "Künsch (1989) block bootstrap; Diebold & Mariano (1995), Harvey–Leybourne–Newbold (1997); Vovk et al. (2005), Angelopoulos & Bates (2023) conformal prediction; "
        "Page (1954) CUSUM, NIST/SEMATECH e-Handbook.", "small")]

doc = SimpleDocTemplate(str(OUT_PDF), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Mô tả model dự báo giá cước — Spotter AI", author="Spotter AI assessment", subject="FreightRateModel")
doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
print(f"wrote {OUT_PDF} ({os.path.getsize(OUT_PDF) / 1024:.0f} KB)")
