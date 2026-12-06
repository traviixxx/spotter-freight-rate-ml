# Báo cáo Kỹ thuật — Refactor Hệ thống Dự báo Cước Spotter AI (v2.0.0)

**Đối tượng đọc:** Engineering Lead / Reviewer kỹ thuật ML & Pricing Ops.
**Phạm vi.** Refactor toàn diện nhánh `baseline-f913a36` theo bộ quy chuẩn `forecast-skills` (DataOps, EDA, Modeling, Evaluation, Decision, MLOps). Tiêu chí xuyên suốt: chất lượng, độ an toàn và khả năng giải thích của giá báo cho vận hành.
**Cách kiểm chứng.** Mọi con số dưới đây được sinh tự động từ `reports/validation_metrics.json`, `reports/inference_summary.json` và thư mục bằng chứng `reports/evidence/` (`e01`–`e06`). Artifact SHA-256: `373ad89ee5a0d51627f6a2e5dfe4d61076e471e795a4ee7b91ad121152bd6395`.
**Giới hạn.** Tập `data/validation.csv` (11–12/2025) không có nhãn công khai nên mọi đánh giá trên nhãn được đo trên 4 fold rolling-origin (05–10/2025) và 3 tập holdout thành phố mới; dữ liệu mang cấu trúc tổng hợp có quy luật rõ.
**Quy ước.** `bias = mean(p - y)` (dương = báo cao hơn thực tế), `score = 100 × (1 - WAPE)`, `level_share = |bias| / MAE`, khoảng tin cậy bootstrap khối ngày ghép cặp dùng chung trọng số giữa các fold chồng lịch (184 ngày duy nhất, 2,000 lần lặp, không gồm phương sai seed vì model chính tất định).

## 1. Kết luận
- **Phán quyết:** Kiến trúc refactor **EIV-Denoised Standardized Ridge + 2D Thin-Plate Spline + Variance-Components Lane EB** đạt điểm tổng hợp 4-fold rolling-origin `score = 98.696` (`MAE = $30.89`, `RMSE = $47.04`, `MAPE = 1.29%`, `bias = -0.24%`), khắc phục triệt để toàn bộ lỗi sản xuất của bản `f913a36` trong khi huấn luyện nhanh hơn ~30× (`0.74s` trên máy thử nghiệm), tất định tuyệt đối (0 phương sai seed) và giải thích được từng hệ số nhân của giá.
- **DataOps:** Đã xác định đúng bản chất `quote_signal` là **rò rỉ nhãn gần tất định** (`|r| = 0.997` trên 98% dòng lõi), tách riêng hợp đồng đầu vào phục vụ và hợp đồng nhãn huấn luyện (`677` dòng nhãn lỗi được cách ly qua ngưỡng tương đối `6.0 MAD` vào `reports/label_quarantine.csv`).
- **An toàn ngoại suy & Phục vụ:** Xóa bỏ hoàn toàn vách `-9.04%` giao năm (chuyển sang xu hướng ngày liên tục), xóa lỗi `-24%` trên tuyến `NY ↔ Allentown` (bỏ `log(haversine)` đồng tuyến → **`0` báo giá dưới envelope** trong 12,000 chuyến validation), và xóa rò rỉ batch `mi_daily` (gọi lẻ trùng gọi lô đến `1e-12`).
- **Đơn giản hơn nhưng tương đương/tốt hơn:** Bỏ tầng HGB residual sau khi ablation bootstrap chứng minh HGB chỉ đổi MAE `-0.14` USD (`0.006%` giá trị chuyến) trong khi thêm phương sai seed và làm mất khả năng phân rã giá cộng tính.

## 2. Kết quả 4-Fold Expanding-Window Rolling-Origin CV & Ablation
| Fold (Tầm nhìn 2 tháng) | n | MAE ($) | RMSE ($) | Bias (%) | Score | MAPE (%) | Lệch ≤5% (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1_JanApr_to_MayJun | 9,571 | $37.94 | $61.18 | -0.85% | 98.436 | 1.50% | 99.0% |
| F2_JanJun_to_JulAug | 9,538 | $28.58 | $41.32 | +0.19% | 98.782 | 1.22% | 99.9% |
| F3_JanJul_to_AugSep | 9,297 | $28.22 | $40.54 | -0.16% | 98.796 | 1.22% | 99.8% |
| F4_JanAug_to_SepOct | 9,379 | $28.70 | $41.57 | -0.11% | 98.784 | 1.23% | 99.8% |
| **Gộp 4-Fold sạch (184 ngày)** | **37,785** | **$30.89** | **$47.04** | **-0.24%** | **98.696** | **1.29%** | **99.6%** |
| F4 gốc chưa lọc (gồm ~1.4% nhãn lỗi) | 9,523 | $84.87 | $627.90 | -1.52% | 96.453 | 3.76% | 98.3% |

### Bảng Ablation (Bootstrap khối ngày ghép cặp, `stat(Biến thể) - stat(Production)` — dương = Production tốt hơn)
| Biến thể so với Production | ΔMAE ($) | 95% CI ΔMAE | ΔRMSE ($) | 95% CI ΔRMSE | Quyết định |
|---|---:|---|---:|---|---|
| Ablation_No_EIV_Denoise | +4.69 | [+3.88, +5.48] | +5.44 | [+4.48, +6.32] | Giữ EIV train-only denoise |
| Ablation_No_Lane_EB | +3.83 | [+3.58, +4.11] | +5.48 | [+5.08, +5.94] | Giữ Lane EB (k=2.29, slope=1.022) |
| Ablation_No_Harmonics | +2.29 | [+1.90, +2.67] | +3.06 | [+2.55, +3.57] | Giữ Fourier 1 năm |
| Ablation_With_Smearing | -0.03 | [-0.03, -0.02] | -0.03 | [-0.03, -0.02] | Bỏ smearing (trang trí, ≈1.0001) |
| Ablation_Add_HGB_Residual | -0.14 | [-0.22, -0.05] | -0.17 | [-0.29, -0.04] | Bỏ HGB residual (lợi ích <0.01%, mất giải thích) |

## 3. Kiểm chứng Tổng quát Không gian (3 Tập Thành phố Mới gồm Rìa Bao Lồi)
| Tập 8 thành phố ẩn | n chuyến mới | MAPE có 2D TPS | RMSE có 2D TPS | MAPE không TPS |
|---|---:|---:|---:|---:|
| Set1_Geographic_Mix | 1,844 | 1.42% | $56.00 | 2.01% |
| Set2_Convex_Hull_Edges | 2,018 | 1.39% | $58.22 | 2.14% |
| Set3_Midwest_South_Hubs | 2,550 | 1.43% | $41.71 | 1.88% |

## 4. Tầng Quyết định: Dải Conformal Tách Rời, Chính sách Phân vị, Hiệu chỉnh 7 ngày & Giám sát
- **Dải conformal 90% tách rời (ID, ngày và thành phố không giao nhau):**
  - `standard`: nửa bề rộng `±2.46%`, độ phủ kiểm tra Tháng 10 = `88.8%` (`n_test=4,700`).
  - `missing_feature`: nửa bề rộng `±4.48%`, độ phủ kiểm tra = `69.9%` (`n_test=73` — `<200` mẫu nên chỉ hiển thị, chưa duyệt tự động).
  - `unseen_city` (hiệu chuẩn Tháng 9 trên 4 thành phố ẩn, chấm Tháng 10 trên 4 thành phố ẩn khác): nửa bề rộng `±3.09%`, độ phủ kiểm tra = `90.2%` (`n_test=532`).
- **Chốt chặn Envelope trên 12,000 chuyến validation:** `{'OK': 12000}` (`0` ca dưới envelope).
- **Hiệu chỉnh mức trực tuyến 7 ngày trên F4:** Chưa hiệu chỉnh `MAE=$28.70` (`bias=-0.11%`) → `lag=1d`: `MAE=$28.43` (`bias=+0.08%`), `lag=3d`: `MAE=$28.54`, `lag=7d`: `MAE=$28.71`.
- **Độ nhạy cảnh báo & CUSUM:** Ngưỡng `score = 95%` chỉ kích hoạt khi lệch hệ thống `+5.2%` hoặc `-4.9%` (tương đương vùng mù `$1,151,067` trên sổ F4). Do đó cần chạy song song **NIST CUSUM** theo bias log hàng ngày (`k=0.5, h=4.5`, `max_pos=1.99`, `max_neg=31.26`, số ngày báo động trên F4: `28`).

### Bảng Chính sách Phân vị Chào giá (F4 ngoài mẫu)
| Phân vị | Hệ số nhân | Tăng giá (%) | Chênh trên chuyến trung vị ($) | Tỷ lệ thị trường cao hơn giá chào (%) | Hụt trung bình ($) | Thừa trung bình ($) |
|---:|---:|---:|---:|---:|---:|---:|
| P50 | 1.0020 | +0.20% | $+4.17 | 49.99% | $13.27 | $15.41 |
| P70 | 1.0099 | +0.99% | $+20.20 | 30.00% | $6.35 | $26.99 |
| P80 | 1.0147 | +1.47% | $+30.13 | 20.00% | $3.74 | $35.82 |
| P90 | 1.0216 | +2.16% | $+44.14 | 10.00% | $1.65 | $49.88 |

## 5. Phụ lục Tái lập & Kiểm thử Bất biến
- Artifact manifest: `models/freight_rate_model.manifest.json` (tự động kiểm tra SHA-256, phiên bản thư viện và horizon `<= 61` ngày trước khi chạy `predict.py`; `model.predict` cũng từ chối ngày ngoài horizon).
- Kiểm thử bất biến: `python tests/test_invariants.py` (8/8 PASS).
- Bằng chứng thực thi: `reports/evidence/e01_audit_out.txt`, `e02_eda_out.txt`, `e03_ladder_out.txt`, `e04_train_validate_out.txt`, `e05_invariants_out.txt`, `e06_repro_check_out.txt`.
