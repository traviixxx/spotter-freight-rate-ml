# Chỉ mục các bản review và bằng chứng

Các bản review dưới đây được mang từ nhánh `main` sang nhánh `baseline-f913a36`. Chúng là **hồ sơ lịch sử**: mỗi bản đánh giá đúng phiên bản ghi ở cột "Đối tượng", và con số trong đó thuộc về phiên bản ấy, không phải model hiện tại của nhánh này (`FreightRateModel`: Log-Ridge + TPS + Lane EB).

| Tài liệu | Đối tượng | Nội dung chính |
|---|---|---|
| [Spotter_AI_V1_Review.md](Spotter_AI_V1_Review.md) | `f913a36` (hybrid có HGB) | Phụ thuộc batch, gate dữ liệu, kiến trúc phục vụ, thử MLP residual, dải P49–P51 |
| [Spotter_AI_Critique_f913a36.md](Spotter_AI_Critique_f913a36.md) | `f913a36` | Phản biện 4 trục (MLOps, DataOps, Thuật toán, Giải thuật), bản đã được hiệu đính ở `2551123` |
| [Spotter_AI_Review_87debaa.md](Spotter_AI_Review_87debaa.md) | Bản phản biện ở `87debaa` | Sửa lỗi phương pháp: bootstrap fold chồng ngày, conformal trùng mã chuyến, look-ahead; RCA MLP |
| [Spotter_AI_Review_aa90aaa.md](Spotter_AI_Review_aa90aaa.md) | Thí nghiệm MLP ở `aa90aaa` | Chấm RCA theo 7 tiêu chí, lặp 4 mốc cắt, độ nhạy ngưỡng cảnh báo |
| [Thiet_ke_ML_du_bao_gia_cuoc.pdf](Thiet_ke_ML_du_bao_gia_cuoc.pdf) | `aa90aaa` | Thiết kế và kết quả thử nghiệm MLP; ví dụ giá Syracuse → Mobile tính bằng model cũ |
| [Spotter_AI_Compare_baseline_vs_main.md](Spotter_AI_Compare_baseline_vs_main.md) | `7752f48` so với `7e6d9c6` | So sánh hai nhánh trên cùng dữ liệu; kiểm chứng sau khi sửa hai lỗi P0 |

## Chạy lại bằng chứng

| Thư mục | Cần gì |
|---|---|
| `critique_f913a36_evidence/a01`–`a08` | Tham số đầu là snapshot `git archive f913a36` (chạy được từ nhánh này) |
| `critique_f913a36_evidence/a09_enrichment_replay.py` | Import `HybridFreightRateModel` từ repo đang checkout: chỉ chạy trên nhánh `main` |
| `review_aa90aaa_evidence/a10`, `a11` | Tham số đầu là snapshot `git archive aa90aaa` |
| `compare_baseline_vs_main_evidence/c01`–`c04` | Snapshot `f913a36` và `7752f48`; xem phụ lục của báo cáo so sánh |

## Thành phần mang từ `main` đã được nối lại với model mới

| Thành phần | Thay đổi |
|---|---|
| `src/generate_pricing_dashboard.py` | Dùng `FreightRateModel` và `src.contracts.haversine_miles`; dừng nếu model từ chối một dòng replay hợp lệ. `modelVersion` = `ridge-tps-eb-replay-2025-06-30` |
| `reports/pricing_dashboard_data.js` | Dựng lại bằng model mới: score 7 ngày đến 24/10 là 98.58% (model cũ 98.22%), MAE $33.47 (cũ $41.80). Giá P50 của 188 kịch bản dịch trung bình +0.47% |
| `src/data_quality.py` | Giữ nguyên (gate cho replay, không phụ thuộc model) |
| `src/evaluate_tabular_mlp.py` | Đổi import `haversine_miles` sang `src.contracts`; chạy lại cho `ml_data_kpis.json`, `ml_load_table.csv.gz` và `mlp_d1_challenger.joblib` trùng từng byte với bản trên `main` |
| `reports/loom_animations/*`, `Loom_Walkthrough_Guide.md` | Viết lại theo model mới: rò rỉ `quote_signal`, cổng nhãn 6-MAD, Log-Ridge + TPS + Lane EB, số liệu CV, biểu đồ tháng 12 mới. Biểu đồ benchmark vẫn đặt hybrid cũ cạnh model mới để so sánh |
