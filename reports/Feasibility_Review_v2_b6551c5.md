# Đánh giá tính khả thi và phản biện nhánh `v2/bid-ask-forecast` tại commit `b6551c5`

**Phạm vi.** Đánh giá độc lập nhánh `v2/bid-ask-forecast` tại `HEAD = b6551c5` (*Close four P1 findings: horizon and blank-location refusals, system-side margin policy, service-date band*), đối chiếu thêm với bản sửa chưa commit của `reports/V2.md` trên cây làm việc và bản gốc `f913a36`. Tiêu chí xuyên suốt: **tính khả thi kỹ thuật, thống kê và thương mại** khi dùng cho (i) bài nộp assessment, (ii) bàn hỗ trợ báo giá của Sales có người duyệt, (iii) cổng tự động duyệt biên lợi nhuận, và (iv) mục tiêu dự báo hai chiều `bid/ask` kỳ hạn 1–30 ngày.

**Cách hiểu yêu cầu.** "Tính khả thi của `v2/bid-ask-forecast`" được chấm tách bạch theo **5 thành phần thực tế** (model `posted_rate`, bàn đàm phán HTML/JS, cổng duyệt margin CLI, hạ tầng MLOps/DataOps, và bài toán dự báo `bid/ask` 1–30 ngày) trên ba mức: **Khả thi**, **Khả thi có điều kiện**, và **Chưa khả thi (thiếu dữ liệu hoặc chặn bởi thiết kế)**, kèm điều kiện nghiệm thu đo được.

**Cách kiểm chứng.** Trích xuất bản sao sạch từ `git archive b6551c5` sang `/tmp/snap_b6551c5` và `git archive f913a36` sang `/tmp/snap_f913a36`; chạy lại toàn bộ test Python, test JS (qua JavaScriptCore vì máy không cài `node`), `predict.py`, `score.py` và các script sinh dashboard; chạy 4 bộ script kiểm chứng mới (`s01`–`s04`) lưu tại [review_b6551c5_evidence/](review_b6551c5_evidence/). Mọi khoảng tin cậy chênh lệch dùng paired day-block bootstrap (`2,000` lần lấy mẫu, một trọng số chung cho mỗi ngày giữa các cửa sổ chồng lịch).

**Giới hạn.** Tập dữ liệu chỉ chứa giá đăng một chiều (`posted_rate`, USD/chuyến) giai đoạn 01–10/2025 (`48,000` dòng) và tập chấm không nhãn giai đoạn 11–12/2025 (`12,000` dòng). Không có lịch sử `bid` của chủ hàng, `ask` của nhà xe, giá chốt (`settled_rate`), chi phí mua xe thực tế hay kết quả thắng/thua (`win/loss`), nên không có phép đo nào kiểm chứng trực tiếp lợi nhuận thực tế. Dashboard HTML được kiểm tra qua dữ liệu xuất và thực thi logic JS (`sales_economics.js`, `sales_price_chart.js`), không mở trình duyệt thủ công.

**Quy ước.** `MAE`, `RMSE` tính bằng USD/chuyến trên dòng sạch ngoài mẫu; `bias_pct = 100 * mean(p - y) / mean(y)` (dương là báo cao hơn nhãn); `score = 100 * (1 - WAPE)`; `MAPE = 100 * mean(|p - y| / y)`; `level_share = |mean(p - y)| / MAE` (gần `1.0` nghĩa là sai số chủ yếu do lệch mức chung).

---

## 1. Kết luận tổng hợp và Bảng phán quyết tính khả thi

- **Phán quyết chung:** Nhánh `v2/bid-ask-forecast` (`b6551c5`) **khả thi hoàn toàn** cho bài nộp dự báo `posted_rate` và **khả thi có điều kiện** như công cụ tính nháp hỗ trợ Sales có người duyệt, nhưng **chưa khả thi** cho phê duyệt báo giá tự động và **chưa khả thi về mặt dữ liệu** cho mục tiêu đúng như tên nhánh là dự báo `bid/ask` hai chiều 1–30 ngày (`0` dòng dữ liệu `bid/ask` và `0` mô hình `bid/ask` trong repo).
- **Điểm mạnh đã kiểm chứng (`s01`):** Tái lập sạch từ `git archive b6551c5` đạt `10/10` unit test, `8/8` test bất biến, `2/2` bộ test JS và khớp từng byte SHA-256 trên cả 6 tệp đầu ra (`validation_predictions.csv`, `december_chart_inputs.csv`, `validation_pricing_decisions.csv`, `inference_summary.json`, `sales_reference.js`, `Sales_Mitigation_Dashboard.html`). Bốn lỗi P1 của vòng trước (vượt horizon khi gọi thẳng model, tên thành phố rỗng, tham số chính sách nằm trong JSON của Sales, và vẽ dải 90% sai độ phủ ngoài ngày chạy) đều đã được đóng đúng cơ chế.
- **Phát hiện thống kê mới giải quyết câu hỏi bỏ ngỏ trong `V2.md` (`s04`):** Các báo cáo trước ghi nhận `v2` kém `f913a36` Hybrid `+$4.41` MAE ở kỳ ít dữ liệu (`F1`, 4 tháng train: `$37.94` so với `$33.53`) nhưng chưa rõ nguyên nhân. Phân rã từng bước trên đúng `9,571` chuyến `F1` cho thấy `$33.53` của `f913a36` là **hệ quả của phép so sánh không cân**: `f913a36` được chấm theo cả lô `9,571` dòng nên biến `mi_daily` nhìn trộm trung bình `~160` chuyến cùng ngày ở tập test (giúp giảm `$43.27` MAE). Khi đặt cả hai vào **cùng chế độ chấm lẻ trực tuyến (single-row idempotent)**, `f913a36` Hybrid vọt sai số lên **`MAE = $76.79`, `RMSE = $108.62`, `bias = +2.94%`** (do bộ dự báo lịch 4 tháng ngoại suy lệch mức), tức **`v2` (`MAE = $37.94`) thực chất tốt hơn `f913a36` tới `$38.85`/chuyến (`-50.6%`)** khi phục vụ đơn lẻ. Thêm HGB vào `v2` chỉ giảm `$0.73` MAE, trong khi hiệu chỉnh mức trượt 7 ngày (`lag = 1d`) hạ MAE của `v2` trên `F1` xuống **`$32.87`** (`-$5.07`, CI 95% `[-6.21, -4.09]`).
- **Điểm nghẽn P1 mới ở cổng quyết định CLI (`s02`):** Dù giao diện web đã chuyển sang neo vào giá `Advanced` (`predicted_rate`), hàm `_assess_load` trong `src/quote_decisions.py` vẫn **bắt buộc phải có `P50` lịch sử mới chạy `assess_quote`**. Hệ quả là **`1,867 / 12,000` chuyến (`15.56%`) — bao gồm `1,447 / 1,447` (`100%`) chuyến đi qua 8 thành phố mở rộng — bị xoá trắng `quote_usd`, `margin_quality_pct` và `floor_usd`** ngay cả khi Sales gửi đầy đủ báo cáo hợp lệ.
- **Lỗ hổng kiểm soát giá chào và giả định kinh tế FTL (`s02`, `s03`):** Cổng margin không đối chiếu `quote_usd` với `predicted_rate` hay dải 90% của model mà chỉ kiểm tra `PriceEnvelope` theo `equipment | distance_bucket` (rộng trung vị `-27.0%` đến `+27.9%` quanh giá model), cho phép báo giá thấp hơn model **`-26.4%`** (`$629.64` so với `$855.16` ở `TE-000001`) vẫn đạt `MARGIN_PASS` nếu Sales tự khai chi phí thấp. Đồng thời, công thức giảm tải `maxLoad` trên hai dashboard giả định chi phí nhà xe giảm tuyến tính theo lb (`-30.0%` khi giảm tải từ `40,000` xuống `20,000 lb` ở kịch bản mẫu), trong khi dữ liệu cước xe nguyên chuyến (FTL) và chính `FreightRateModel` cho thấy giá thị trường chỉ giảm **`-6.40%`** (`R²(|weight|, log RPM) = 0.0388`).
- **Tính khả thi dự báo trước 1–30 ngày (`s04`):** Với `posted_rate` khi chưa biết `market_index` tương lai (chỉ dùng thông tin `<= mốc cắt` qua 6 mốc cắt), `FreightRateModel` đạt **MAPE `1.61%` (1–7 ngày) đến `2.71%` (22–30 ngày)**, thắng `P50` lịch sử `-$59.67` MAE (`[-63.13, -56.04]`) và phủ `100%` chuyến (so với `89.7%`), nhưng `bias` 30 ngày đảo dấu từ `-2.37%` đến `+3.71%` theo chu kỳ vĩ mô.

### Bảng 1A. Phán quyết tính khả thi theo từng thành phần

| Thành phần | Phán quyết | Căn cứ đo được (`s01`–`s04`) | Điều kiện bắt buộc trước khi vận hành thật |
|---|---|---|---|
| **1. Model `posted_rate` & gói nộp Assessment** (`src/model.py`, `predict.py`) | **Khả thi** | Tái lập trùng 100% SHA-256; fit `0.4–0.7s`; 4-fold pooled `MAE = $30.89`, `MAPE = 1.29%`; idempotent tuyệt đối; thắng cả `f913a36` ở chế độ chấm lẻ trên `F1` (`$37.94` vs `$76.79`) | Chặn thêm cận dưới ngày (`date <= cutoff`) trong `validate_serving_inputs`; tăng `GATE_VERSION` khi đổi luật |
| **2. Bàn đàm phán & Mitigation HTML/JS** (`Spotter_AI_Pricing_Dashboard.html`, `Sales_Mitigation_Dashboard.html`) | **Khả thi có điều kiện** (chỉ hỗ trợ người duyệt) | Toán cent chính xác; dải 90% chỉ vẽ tại ngày chạy; phủ đủ `12,000` chuyến nhờ `Advanced` | Thêm dòng `Advanced` vào `sales_economics.js` (`quoteScenarios`, `summarizePeriod`); cảnh báo rõ `maxLoad` chỉ áp dụng cho hợp đồng tính cước theo tấn/cwt, không áp dụng cho FTL trọn chuyến |
| **3. Cổng duyệt biên lợi nhuận CLI (`Quality`)** (`src/market_quality.py`, `src/quote_decisions.py`) | **Khả thi có điều kiện** cho gắn cờ; **Không khả thi** cho duyệt tự động | Đã khoá `DEFAULT_POLICY`; nhưng khoá cứng `1,867` chuyến thiếu `P50` (`100%` thành phố mới), cho lọt giá thấp `-26.4%` khi tự khai chi phí thấp, chưa có dữ liệu chi phí thật để hiệu chuẩn | Bỏ phụ thuộc bắt buộc vào `P50` trong `_assess_load`; thêm chốt chặn theo dải 90% của model; đặt ngưỡng tổng trọng số bằng chứng tối thiểu; thu dữ liệu chi phí thực để đo Brier/calibration |
| **4. Dự báo trước `posted_rate` 1–30 ngày** (không dùng `market_index` tương lai) | **Khả thi có điều kiện** | 6 mốc cắt: MAPE `1.61%` (`1–7d`) → `2.71%` (`22–30d`), tốt hơn `P50` `$59.67`/chuyến; nhưng `bias` kỳ 30 ngày dao động `-2.37%..+3.71%` do thiếu mức `market_index` tương lai | Nới dải conformal theo kỳ hạn `h` (`±2.5%` ngày 0 → `±3.5%–5.1%` ngày 3–28); gắn giám sát CUSUM bias có dấu và hiệu chỉnh mức từ nhãn đã về |
| **5. Dự báo hai chiều `bid/ask` & tối ưu xác suất thắng** | **Không khả thi trên dữ liệu hiện tại** | `0` bản ghi `bid`, `ask`, `settled_rate`, `carrier_cost`, `win/loss` trong toàn bộ repo | Xây dựng nhật ký sự kiện báo giá hai chiều có `available_at` (gồm cả báo giá thua) qua tối thiểu 2–3 chu kỳ thị trường trước khi huấn luyện |

### Bảng 1B. Tác động đo được của các phát hiện còn mở tại `b6551c5`

| Mã | Vấn đề | Trục | Mức đo được | Phạm vi ảnh hưởng | Mục |
|---|---|---|---|---|---|
| **D1** | `_assess_load` xoá trắng đánh giá margin khi thiếu `P50` lịch sử | Giải thuật / DataOps | `0 / 1,867` chuyến có `quote_usd`, `Quality`, `floor_usd` dù báo cáo hợp lệ | `15.56%` tập chấm (`100%` chuyến qua 8 thành phố mới) | 4.1 |
| **D2** | Cổng margin không so `quote_usd` với model + tự khai chi phí + lỗi ghép cờ `p50_envelope_flag` | Giải thuật | Giá `$629.64` (`-26.4%` so với model `$855.16`) vẫn `MARGIN_PASS`; `2` chuyến thật bị chặn oan vì `P50` vượt envelope | Mọi chuyến dùng `--sales-market` | 4.2 |
| **G1** | `sales_economics.js` thiếu dòng `Advanced`, cộng gộp lệch mẫu giữa `P50` và `Ask` | Giải thuật / UI | Gộp 1 chuyến ngắn có `P50` (`$946`) + 1 chuyến dài thiếu `P50` (`$3,200`) báo `avg P50 = $946` cạnh `avg Ask = $2,050` | Toàn bộ bảng kỳ trên `Spotter_AI_Pricing_Dashboard.html` | 5.1 |
| **G2** | Công thức chi phí tuyến tính theo lb (`maxLoad`) lệch cơ chế giá FTL | Giải thuật / Kinh tế | Giảm nửa tải `40k → 20k lb`: demo giảm chi phí `-30.0%`, nhưng giá FTL model chỉ giảm `-6.40%` (`R² = 0.0388`) | Khuyến nghị giảm tải trên cả hai dashboard Sales | 5.2 |
| **M1** | Thiếu cận dưới ngày ở `validate_serving_inputs` & nổ cả batch ở `sales_decisions` | MLOps / DataOps | `model.predict(date='2015-01-01')` trả `$392.44 (OK)`; 1 dòng `2025-10-31` có `P50` làm sập cả lô `12,000` dòng | Mọi lời gọi trực tiếp `model.predict` và `predict_quotes` | 3.1 |
| **M2** | Lệch quy tắc đầu vào giữa `data_quality.py` (replay) và `contracts.py` (serving) | DataOps | `4/4` dòng hỏng (`(0,0)`, `6,000 mi`, `500k lb`, `MI=10.5`) được replay nhận nhưng serving từ chối | Dashboard replay lịch sử so với luồng phục vụ | 3.2 |
| **M3** | Tài liệu `V2.md` (working tree) và metadata manifest trôi phiên bản so với code `b6551c5` | MLOps | `3` khẳng định cũ trong `V2.md`; `manifest.git_sha` vẫn trỏ `f913a36`; `18.55 MB` file tĩnh trong Git | Người vận hành / người chấm đọc `V2.md` và `README.md` | 3.3 |

---

## 2. Đối chiếu tuyên bố với kiểm chứng

| Tuyên bố | Nguồn | Kết quả kiểm chứng (`s01`–`s04`) |
|---|---|---|
| File nộp, biểu đồ tháng 12, bảng quyết định và dashboard không đổi byte sau 4 bản vá P1 | Commit message `b6551c5` | **Đúng.** Cả 6 tệp đầu ra khớp tuyệt đối SHA-256 khi chạy lại từ `/tmp/snap_b6551c5` (`s01_out.txt`). |
| Hợp đồng đầu vào từ chối ngày quá 61 ngày sau mốc train cuối trên mọi đường gọi model | Commit message `b6551c5` | **Đúng cho cận trên (`> 2025-12-31`), thiếu cận dưới.** `2026-01-01` bị từ chối (`INPUT_DATE_BEYOND_HORIZON`), nhưng `2025-10-31` và `2015-01-01` vẫn trả `status = OK` (`s02_out.txt`). |
| `min_margin`, `half_life_days`, `target_quality` thuộc `DEFAULT_POLICY`; báo cáo Sales gửi kèm sẽ bị từ chối | `README.md` dòng 112, `b6551c5` | **Đúng.** Cả 3 trường đều trả `REVIEW / INVALID_MARKET_DATA` (`test_market_quality.py`, `s01_out.txt`). |
| Biểu đồ `Advanced` chỉ vẽ khoảng 90% tại ngày vận chuyển | `README.md` dòng 118, `sales_price_chart.js` | **Đúng trên code và biểu đồ**, nhưng `V2.md` dòng 28 (cây làm việc) vẫn viết *"Dải Advanced mục tiêu 90% mô tả bất định giá theo ngày"* (`s01_out.txt`). |
| *"Cổng thời hạn nằm ở CLI. Gọi model trực tiếp ngoài thời hạn vẫn có thể trả giá."* | `reports/V2.md` dòng 41 | **Sai đối với `b6551c5` (tài liệu trôi).** `b6551c5` đã chặn `> 2025-12-31` ngay trong `validate_serving_inputs` (`s01_out.txt`, `s02_out.txt`). |
| *"8 unit test Python, 7 kiểm tra bất biến và bộ kiểm tra kinh tế Sales bằng Node đều đạt."* | `reports/V2.md` dòng 60 (`README.md` dòng 104 ghi `7/7`) | **Lệch số lượng (tài liệu cũ).** Thực tế `b6551c5` có **10** unit test Python, **8** kiểm tra bất biến và **2** file test JS; đồng thời môi trường chuẩn không có `node` trong `PATH` (`s01_out.txt`). |
| *"Với bốn tháng train, MAE của bản hiện tại cao hơn 4,42 USD/chuyến... chưa xác định nguyên nhân"* | `reports/V2.md` dòng 26 | **Đúng con số khi chấm lệch chế độ, nhưng đảo chiều khi chấm công bằng.** `f913a36` đạt `$33.53` nhờ dùng `mi_daily` trung bình lô test; khi chấm đơn lẻ như `v2`, `f913a36` vọt lên `$76.79` MAE, kém `v2` `$38.85`/chuyến (`s04_out.txt`). |
| *"Khi thiếu P50, vẫn dùng được Advanced"* và chọn `v2` cho luồng Sales phê duyệt báo giá | `reports/V2.md` dòng 24, 32 | **Đúng trên HTML, nhưng sai ở luồng duyệt CLI (`predict.py --sales-market`).** Luồng CLI bỏ qua toàn bộ báo cáo của `1,867` chuyến thiếu `P50` (`NO_HISTORICAL_REFERENCE`, `s02_out.txt`). |
| *"Dự báo bid/ask 30 ngày đang chờ dữ liệu quan sát hai chiều"* | `README.md` dòng 122, `V2.md` dòng 40 | **Đúng và minh bạch.** Repo hiện chưa có dữ liệu hay mô hình `bid/ask`. |

---

## 3. Trục MLOps & DataOps

**Nhận định.** Kiến trúc kiểm soát artifact, khoá phụ thuộc (`requirements.lock`), bộ test bất biến và cô lập lỗi theo dòng trong `FreightRateModel` đạt độ chín cao cho bài toán batch/CLI, vượt xa bản gốc `f913a36`. Tuy nhiên, vẫn còn sự bất đối xứng ở cận dưới thời gian, hành vi nổ batch trong lớp quyết định Sales, và độ trôi giữa cổng replay với cổng phục vụ.

**Điểm mạnh đã kiểm chứng:**
- `predict.py` kiểm tra SHA-256 của cả `freight_rate_model.joblib` và `train_test.csv` cùng phiên bản thư viện trước khi chấm; mọi sai lệch đều dừng ngay với mã thoát khác `0`.
- `FreightRateModel.predict_with_details(..., strict=False)` cô lập dòng hỏng trả `NaN` + mã lỗi mà không làm hỏng các dòng hợp lệ cùng lô; kết quả gọi lẻ và gọi theo lô trùng tới `rtol = 1e-12` (`s01_out.txt`).

### Phát hiện M1 (P1/P2) — Thiếu cận dưới ngày trong `validate_serving_inputs` và dừng cả lô trong `sales_decisions`
- **Hiện tượng & Số đo (`s02_out.txt`):**
  1. Gọi `model.predict_with_details(df, enforce_horizon=True)` với `date = "2026-01-01"` bị từ chối (`INPUT_DATE_BEYOND_HORIZON`), nhưng với ngày trong kỳ train hoặc quá khứ xa lại trả `status = OK`: `2025-10-31` ra `$849.86`, `2020-01-01` ra `$560.16`, `2015-01-01` ra `$392.44` (ngoại suy ngược xu hướng tuyến tính `trend_yr`).
  2. Trong `src/quote_decisions.py` (dòng 16–17), một lô 3 chuyến chỉ cần **1 chuyến có tuyến quen mang ngày `<= 2025-10-31`** sẽ ném `ValueError: A frozen reference requires a load after the history cutoff`, làm hỏng toàn bộ lô; ngược lại nếu chuyến sai ngày đó rơi vào **tuyến mới chưa có `P50`**, hàm lại trả `NO_HISTORICAL_REFERENCE` và không báo lỗi ngày.
- **Nguyên nhân:** `validate_serving_inputs` chỉ kiểm tra `dt > valid_until` mà bỏ qua `dt <= train_max_date_`, còn `_assess_load` kiểm tra `service_date <= history_end` sau câu lệnh `if not reference: return ...` bằng `raise ValueError` thay vì gắn mã từ chối theo dòng.
- **Đề xuất:** Đưa cận dưới `dt <= train_max_date_` (`INPUT_DATE_BEFORE_SERVING_WINDOW`) vào `validate_serving_inputs` khi `enforce_horizon=True`, và đổi `raise ValueError` trong `_assess_load` thành trạng thái từ chối theo từng dòng (`SERVICE_DATE_IN_HISTORY`).

### Phát hiện M2 (P2) — Lệch hợp đồng đầu vào giữa `src/data_quality.py` và `src/contracts.py`
- **Hiện tượng & Số đo (`s02_out.txt`):** Trên tập `train_test.csv` gốc, cổng lọc nhãn `data_quality.py` (ngưỡng RPM cứng `1.30–3.80`) và `contracts.py` (`6.0-MAD`) giữ trùng khớp `47,323 / 48,000` dòng (`0` dòng lệch). Tuy nhiên, trên 4 bản ghi đầu vào bất thường (`pickup_lat/lon = (0,0)`, `distance = 6,000` dặm, `weight = 500,000` lb, `market_index = 10.5`), `gate_replay_data` chấp nhận **`4/4` dòng** (`eligible = 4/4`), trong khi `validate_serving_inputs` từ chối **`4/4` dòng**.
- **Nguyên nhân:** `data_quality.py` (dùng cho `generate_pricing_dashboard.py`) giữ quy tắc `v1` (`lat` trong `[-90, 90]`, không chặn `(0,0)`, không chặn trần quãng đường/trọng lượng/chỉ số).
- **Đề xuất:** Cho `generate_pricing_dashboard.py` gọi trực tiếp `validate_serving_inputs` và `filter_training_labels` từ `src/contracts.py` để đảm bảo một nguồn quy tắc duy nhất giữa replay và production.

### Phát hiện M3 (P2) — Trôi tài liệu `V2.md`, metadata manifest và kích thước tệp tĩnh trong Git
- **Hiện tượng & Số đo (`s01_out.txt`):**
  1. `reports/V2.md` (đang có thay đổi chưa commit) vẫn chứa 3 thông tin của các commit trước `b6551c5` (dòng 28, 41, 60); `README.md` dòng 83 yêu cầu lệnh `node ...` nhưng không liệt kê Node.js trong phần cài đặt môi trường (máy thử nghiệm không có `node`), còn dòng 104 vẫn ghi `7/7` invariant tests thay vì `8/8`.
  2. `models/freight_rate_model.manifest.json` vẫn ghi `"git_sha": "f913a36..."` và `"gate_version": "2.0.0"` dù `src/contracts.py` ở `b6551c5` đã thêm hai luật từ chối mới (`INPUT_DATE_BEYOND_HORIZON`, `INPUT_LOCATION_MISSING`).
  3. Nhánh lưu trực tiếp `18.55 MB` tệp dữ liệu sinh tự động trong Git (riêng `reports/sales_reference.js` chiếm `8.52 MB` do nhúng mảng `12,000 × 61` giá theo ngày).
- **Đề xuất:** Đồng bộ lại `V2.md` và `README.md`; tăng `GATE_VERSION` lên `2.1.0` ở lần đóng gói artifact tới; chuyển các bundle `.js`/`.html` dung lượng lớn sang bước build CI/release artifact thay vì commit tay vào nhánh mã nguồn.

---

## 4. Trục Thuật toán & Thống kê dự báo (RCA `F1` và Kỳ hạn 1–30 ngày)

**Nhận định.** Kiến trúc `FreightRateModel` (`EIV Standardized Log-Ridge + 2D TPS + Variance-Components Lane EB`) rất vững chắc, giải thích được từng thừa số giá nhân, và không thua kém mô hình phức tạp hơn khi so sánh công bằng cùng điều kiện thông tin lúc phục vụ.

### 4.1. Giải mã câu hỏi bỏ ngỏ ở `V2.md`: Vì sao `F1` (4 tháng train) từng hiện khoảng cách `+$4.41` MAE?

> **Triệu chứng.** Trên kỳ kiểm định đầu tiên `F1` (train `01–04/2025`, chấm `9,571` chuyến sạch `05–06/2025`), các báo cáo trước ghi nhận `v2` có `MAE = $37.94` so với `$33.53` của `f913a36` Hybrid (`+$4.41`/chuyến), trong khi ở `F2–F4` hai bên ngang nhau (`-$0.01`/chuyến, CI `[-0.15, +0.12]`).
> **Nguyên nhân gốc.** Khoảng cách `$4.41` không phải do `v2` thiếu cây quyết định HGB, mà là **ảo ảnh từ việc chấm `f913a36` theo cả lô test (`9,571` dòng)** — cho phép biến `mi_daily` của `f913a36` lấy trung bình `~160` chuyến cùng ngày trong tương lai để khử nhiễu `market_index` lúc dự báo, trong khi `v2` chấm độc lập từng dòng.
> **Yếu tố đóng góp.** (a) Ở `Jan–Apr`, ba biến lịch `[trend_yr, sin_1yr, cos_1yr]` đa cộng tuyến rất mạnh (`condition_number = 44.2`, `VIF(trend_yr) = 421.6`, `VIF(cos_1yr) = 242.4`, giảm dần về `VIF = 6.2` khi đủ 10 tháng). (b) Khi chấm đơn lẻ không có lô test đi kèm, `f913a36` thay `mi_daily` bằng `MarketIndexForecaster` bậc 2 fit trên vỏn vẹn 4 tháng nên ngoại suy vọt mức `+2.94%` (`level_share = 0.93`). (c) Thêm HGB vào `v2` chỉ đóng góp `-$0.73` MAE.
> **Bằng chứng (`s04_out.txt`).** Bảng phân rã đối chứng trên đúng `9,571` chuyến `F1`:
> - `f913a36` Hybrid chấm **theo lô test** (nhìn trộm `mi_daily` cùng ngày): `MAE = $33.53`, `RMSE = $48.93`, `bias = -0.68%`.
> - `f913a36` Hybrid chấm **đơn lẻ từng chuyến** (công bằng với `v2`): **`MAE = $76.79`**, `RMSE = $108.62`, `bias = +2.94%`, `level_share = 0.93`.
> - `v2` Production chấm **đơn lẻ từng chuyến** (`Arm0`): **`MAE = $37.94`**, `RMSE = $61.18`, `bias = -0.85%`, `level_share = 0.54` (**thắng `f913a36` đơn lẻ `-$38.85`/chuyến**).
> - `v2` + thêm HGB chấm đơn lẻ (`Arm2`): `MAE = $37.21` (`-$0.73`, CI `[-1.03, -0.49]`).
> - `v2` + bỏ harmonics 1 năm (`Arm1`): `MAE = $38.90` (`+$0.95`, CI `[+0.74, +1.19]` — bác bỏ giả thuyết bỏ thẳng harmonics).
> **Hành động.** Không cần quay lại mô hình Hybrid/HGB cho thị trường ít lịch sử; thay vào đó, áp dụng **hiệu chỉnh mức trượt 7 ngày từ nhãn đã về (`online_level_recalibration`, `lag = 1d`)** giúp hạ MAE đơn lẻ của `v2` trên `F1` xuống **`$32.87`** (`-$5.07`, CI `[-6.21, -4.09]`, `bias = -0.21%`), vượt cả con số chấm gian theo lô của `f913a36`.

### 4.2. Phân rã thông tin `market_index` trong miền hỗ trợ (`F4`) và tính khả thi kỳ hạn 1–30 ngày (`s04`)

Trên kỳ `F4` (`Sep–Oct`, miền quan sát trung bình ngày của `market_index` là `[0.7667, 1.0686]`), kiểm tra `support_check` xác nhận trung vị tập train (`1.1203`) nằm **ngoài miền 100% số ngày** (bẫy ngoại suy nếu gán cứng trung vị train), trong khi trung bình 14 ngày cuối trước mốc cắt (`0.9604`) và ngày cuối `31/08` (`0.8433`) đều nằm trọn trong miền (`0%` ngoài miền). Phân rã `decompose_gap` từ mức thông tin chỉ có lịch đến khi biết chỉ số ngày chạy (tổng giảm `$35.24` MAE, từ `$63.94` xuống `$28.70`):

| Bước thông tin `market_index` trên `F4` (`n = 9,379`) | MAE (USD) | MAPE | Bias | `level_share` | Mức giảm MAE từng bước | Tỷ trọng đóng góp |
|---|---:|---:|---:|---:|---:|---:|
| 1. Dự báo chỉ số thuần theo lịch (`PointInTime_Calendar_MI`) | `$63.94` | `2.76%` | `-2.51%` | `0.93` | — | gốc |
| 2. Thay bằng mức trượt 14 ngày trước mốc cắt (`PointInTime_Trail14d_MI`) | `$44.08` | `1.84%` | `+0.58%` | `0.31` | `+$19.86` | `56.3%` |
| 3. Biết đúng mức trung bình cả kỳ `Sep–Oct` (`InSupport_PeriodMean_MI`) | `$42.84` | `1.80%` | `-0.09%` | `0.05` | `+$1.24` | `3.5%` |
| 4. Biết đúng `market_index` của chuyến tại ngày chạy (`Oracle_ShipmentDay_MI`) | `$28.70` | `1.23%` | `-0.11%` | `0.09` | `+$14.14` | `40.1%` |

Lặp lại qua **6 mốc cắt cuối tháng** (`30/04` đến `30/09`, tổng `27,829` lượt chuyến, mọi thống kê phụ trợ đều khoá chặt `<= mốc cắt`):

| Kỳ hạn dự báo trước `h` | Biết `MI` ngày chạy (chỉ có lúc giao ngay) | `v2` + `Calendar MI` (`<= cutoff`) | `v2` + `Trail14d MI` + hiệu chỉnh 7d trước mốc cắt | `P50` tuyến lịch sử (`<= cutoff`, độ phủ ~89.6%) |
|---|---:|---:|---:|---:|
| **1–7 ngày** (`n = 6,605`) | `1.23%` (`$29.1`) | `1.61%` (`$38.0`) | `1.74%` (`$41.4`) | `4.35%` (`$102.7`) |
| **8–14 ngày** (`n = 6,400`) | `1.23%` (`$29.3`) | `1.83%` (`$43.4`) | `1.88%` (`$45.1`) | `4.45%` (`$104.9`) |
| **15–21 ngày** (`n = 6,556`) | `1.26%` (`$29.9`) | `2.16%` (`$50.8`) | `1.96%` (`$47.0`) | `4.61%` (`$109.3`) |
| **22–30 ngày** (`n = 8,268`) | `1.26%` (`$30.0`) | `2.71%` (`$64.3`) | `2.44%` (`$58.3`) | `4.84%` (`$115.7`) |

- **Ý nghĩa khả thi:** Dự báo `posted_rate` trước 1–30 ngày không cần `market_index` tương lai hoàn toàn khả thi ở mức sai số `1.6%–2.7%` MAPE, tốt hơn `P50` lịch sử **`-$59.67`/chuyến** (CI 95% `[-63.13, -56.04]`) và định giá được cả `100%` chuyến mới. Tuy nhiên, vì `40.1%` khoảng cách thông tin nằm ở biến động `market_index` theo ngày chạy và `bias` 30 ngày đổi dấu qua các mốc cắt (`-2.37%` ở mốc `30/09` đến `+3.71%` ở mốc `30/04`), hệ thống bắt buộc phải nới rộng dải dự báo theo kỳ hạn `h` thay vì dùng chung dải `±2.46%` của ngày 0.

---

## 5. Trục Giải thuật quyết định & Bàn Sales (`market_quality`, `quote_decisions`, HTML/JS)

**Nhận định.** Phần toán xác suất có điều kiện trong `src/market_quality.py` và số học nguyên cent trong `sales_economics.js` được viết gọn và chính xác, nhưng cách nối chúng vào quy trình nghiệp vụ vận tải nguyên chuyến (FTL) đang có 4 điểm nghẽn lớn cần gỡ trước khi đưa cho Sales dùng thật.

### Phát hiện D1 (P1) — `NO_HISTORICAL_REFERENCE` khoá cứng `1,867 / 12,000` chuyến (`100%` thành phố mới) khỏi cổng CLI Margin
- **Hiện tượng & Số đo (`s02_out.txt`):** Khi truyền báo cáo thị trường hợp lệ, có lãi (`Quality = 100%`) cho cả `12,000` chuyến validation qua `sales_decisions`, toàn bộ `1,867` chuyến thiếu `P50` lịch sử (`1,447 / 1,447 = 100%` chuyến `unseen_city`, `400` chuyến `standard` trên tổ hợp tuyến×xe mới, `20` chuyến `missing_feature`) đều bị trả về `quote_usd = None`, `margin_quality_pct = None`, `floor_usd = None`, `quote_envelope_flag = 'NO_QUOTE'`, `reason = 'NO_HISTORICAL_REFERENCE'`.
- **Nguyên nhân:** `_assess_load` (`src/quote_decisions.py` dòng 11–13) thoát sớm ngay khi `not reference`, và `assess_quote(p50, ...)` đòi `p50 > 0` dù `p50` chỉ dùng duy nhất để chia tỷ số phụ `floor_multiplier = floor / p50` — bản thân `margin_quality_pct` và `floor_usd` hoàn toàn không phụ thuộc vào `p50`.
- **Đề xuất:** Cho `assess_quote` nhận `anchor_usd = predicted_rate` (hoặc `p50` làm trường tuỳ chọn chỉ để tính `floor_multiplier_vs_p50` khi có), giúp `100%` chuyến trên thị trường mở rộng vẫn tính được `Quality`, `floor_usd` và kiểm tra chốt chặn.

### Phát hiện D2 (P1) — Tự khai chi phí + `PriceEnvelope` quá rộng cho lọt báo giá thấp `-26.4%`, đồng thời cờ `P50` làm nhiễu cờ `quote_usd`
- **Hiện tượng & Số đo (`s02_out.txt`):**
  1. Trên `12,000` chuyến validation, `PriceEnvelope` (nhóm theo `equipment | distance_bucket` trên cả 64 thành phố và 10 tháng, nhân dung sai `±10%`) cho phép giá rơi xuống trung vị **`-27.0%`** (phân vị 5% tới `-33.4%`) và vọt lên **`+27.9%`** so với `predicted_rate`. Tại chuyến mẫu `TE-000001` (`predicted_rate = $855.16`, dải 90% `[$834.61, $876.22]`, `P50 = $946.26`), chỉ cần Sales khai chi phí `$503.71` và chào **`quote_usd = $629.64`** (thấp hơn model **`-26.4%`**, thấp hơn `P50` **`-33.5%`**), hệ thống vẫn cấp **`MARGIN_PASS`**.
  2. Ngược lại, ở dòng 20 của `src/quote_decisions.py`, `assess_quote` được truyền `envelope_ok = (reference_flag == "OK")` (cờ của `P50`, không phải cờ của `quote_usd`). Trên tập validation thật có **2 chuyến** mà `P50` bị gắn `ABOVE_ENVELOPE` (và mọi nhóm `< 30` mẫu bị gắn `SPARSE_COMPARABLE`), khiến báo giá `quote_usd` hợp lệ nằm giữa envelope vẫn bị ép sang `ENVELOPE_REVIEW`.
  3. Một ca sự kiện đơn lẻ cách đây 1 năm (`weight = 2^(-365/30) = 2.17e-4`) vẫn cho `resolved_events = 1`, `q = 0.49994563` (thực chất là prior `0.5`) và cho phép `MARGIN_PASS`; ở sát biên 95%, 18 ca âm tính vừa xảy ra cho `margin_quality_pct = 94.999999` (hiển thị làm tròn 1 chữ số là `95.0%`) nhưng quyết định là `REVIEW`.
- **Đề xuất:** (i) Tách `envelope_ok` của `quote_usd` khỏi `p50_envelope_flag`; (ii) bắt buộc chuyển `REVIEW` (`OUTSIDE_MODEL_BAND`) khi `quote_usd` lệch quá dải dự báo (ví dụ ngoài `[band_lo_90, band_hi_90]` hoặc ngưỡng chính sách quanh `predicted_rate`) trừ khi chi phí mua xe lấy từ hợp đồng nhà xe đã khoá trên hệ thống; (iii) yêu cầu tổng trọng số bằng chứng hiệu dụng `sum_weights >= 3.0` trước khi tính `q`, và dùng `Decimal` đã làm tròn nhất quán tới `0.01%` cho cả hiển thị lẫn so ngưỡng.

### Phát hiện G1 (P2) — Bất nhất giữa hai trang HTML và lệch tập mẫu trong bảng tổng hợp kỳ (`Spotter_AI_Pricing_Dashboard.html`)
- **Hiện tượng & Số đo (`s03_out.txt`):** `Sales_Mitigation_Dashboard.html` hiển thị đủ 6 dòng (`P49, P50, P51, Advanced, Ask, Bid`), nhưng `reports/sales_economics.js` (dùng bởi `Spotter_AI_Pricing_Dashboard.html`) chỉ định nghĩa `referenceLevels = ['P49', 'P50', 'P51']` và bỏ qua `Advanced`. Khi lưu 2 chuyến trong cùng tuần — 1 chuyến ngắn có `P50 = $946.26` (`Ask = $900`) và 1 chuyến đường dài qua thành phố mới không có `P50` (`Ask = $3,200`) — hàm `summarizePeriod` xuất `P50: count = 1, averageNet = $946.26, margin = 2.25%` nằm ngay cạnh `Ask: count = 2, averageNet = $2,050.00, margin = 54.88%`.
- **Nguyên nhân:** `summarizePeriod` cộng riêng từng mức giá trên các tập con chuyến khác nhau mà không có dòng `Advanced` (vốn có mặt trên đủ `2/2` chuyến) để làm mẫu số chung.
- **Đề xuất:** Đưa `Advanced` vào `quoteScenarios` và `summarizePeriod`; khi gộp kỳ, chỉ so sánh `Ask` với `P50` trên tập giao các chuyến cùng có `P50` (hoặc dùng `Advanced` làm chuẩn đối chiếu toàn kỳ).

### Phát hiện G2 (P2) — Giả định chi phí tuyến tính theo lb và khuyến nghị hạ tải `maxLoad` lệch thực tế FTL
- **Hiện tượng & Số đo (`s03_out.txt`):** Cả hai trang HTML tính `cost = fixed + ceil(rate * weight / 1000)` và khuyến nghị *"Giữ ask này: tối đa `maxLoad` lb có lãi và đạt biên"*. Với cấu hình mẫu (`fixed = $400`, `rate = $15 / 1,000 lb`), cắt nửa khối lượng hàng từ `40,000 lb` xuống `20,000 lb` làm chi phí giả định giảm **`-30.00%`** (`$1,000 → $700`). Đối chiếu trên `47,026` chuyến sạch của tập phát triển và chính `FreightRateModel`: quãng đường giải thích `R² = 0.9871` phương sai `log(posted_rate)`, còn trọng lượng chỉ giải thích `R² = 0.0388` phương sai `log(RPM)`; trên `TE-000001`, giảm tải từ `40,000 lb` xuống `20,000 lb` chỉ làm giá thị trường dự báo giảm **`-6.40%`** (`$913.70 → $855.21`).
- **Nguyên nhân:** Trong vận tải xe tải nguyên chuyến (FTL spot), nhà xe bán nguyên thùng xe theo dặm chứ không giảm 30% giá mua khi chủ hàng xếp vơi nửa xe; đồng thời nếu giảm nửa hàng trên một chuyến giá trọn gói, chủ hàng vẫn còn `20,000 lb` chưa chở được.
- **Đề xuất:** Đổi cấu hình mặc định trên bàn FTL sang `chi phí cố định + chi phí theo dặm + phụ phí nhiên liệu/bốc dỡ`; chỉ bật cột `maxLoad` khi người dùng chọn rõ loại hình hợp đồng tính cước theo tấn/cwt.

---

## 6. Lộ trình ưu tiên để đưa `v2` vào vận hành thực tế

| Ưu tiên | Hạng mục | Tiêu chí hoàn tất (đo được) | Mục |
|---|---|---|---|
| **P0** | Gỡ khoá `NO_HISTORICAL_REFERENCE` và sửa ghép cờ `p50_envelope_flag` trong `src/quote_decisions.py` | Truyền báo cáo hợp lệ cho `12,000` chuyến: cả `1,867` chuyến thiếu `P50` đều trả đủ `quote_usd`, `margin_quality_pct`, `floor_usd`, `quote_envelope_flag` | D1, D2 |
| **P1** | Đối chiếu `quote_usd` với dải 90% của `FreightRateModel` và yêu cầu trọng số bằng chứng tối thiểu (`sum_w >= 3.0`) trong `market_quality.py` | Ca `quote_usd = $629.64` trên `TE-000001` và ca bằng chứng cũ 1 năm (`w = 2.17e-4`) đều chuyển `REVIEW` kèm mã lý do tường minh | D2 |
| **P1** | Chặn cận dưới ngày (`dt <= train_max_date_`) trong `validate_serving_inputs` và cô lập lỗi theo dòng trong `sales_decisions` | `model.predict(date='2025-10-31')` và `'2015-01-01'` bị từ chối khi `enforce_horizon=True`; 1 dòng sai ngày trong `sales_decisions` không làm sập các dòng còn lại | M1 |
| **P2** | Thêm dòng `Advanced` vào `sales_economics.js`; tách chế độ tính giá FTL (theo dặm/chuyến) khỏi chế độ theo lb (`maxLoad`) | Bảng kỳ trên `Spotter_AI_Pricing_Dashboard.html` luôn có chuẩn `Advanced` đủ `N/N` chuyến; mặc định FTL không gợi ý cắt nửa tải | G1, G2 |
| **P2** | Hợp nhất `src/data_quality.py` về `src/contracts.py`; cập nhật `V2.md`, `README.md` và tăng `GATE_VERSION` | `4/4` ca đầu vào hỏng bị từ chối giống nhau ở cả replay và serving; `V2.md` không còn 3 khẳng định cũ | M2, M3 |
| **P3** | Thiết lập schema ghi nhận nhật ký báo giá hai chiều (`bid`, `ask`, `settled_rate`, `carrier_cost`, `win/loss`, `available_at`) | Tích luỹ đủ dữ liệu lịch sử hai chiều có dấu thời gian trước khi xây mô hình dự báo spread `bid–ask` và xác suất thắng theo giá | Bảng 1A |

---

## 7. Nghi vấn đã kiểm tra và bác bỏ

| Nghi vấn ban đầu | Kết quả đo thực nghiệm |
|---|---|
| Cổng lọc nhãn `data_quality.py` (ngưỡng cứng RPM `1.30–3.80`) làm lệch tập sạch so với `contracts.py` (`6.0-MAD`) trên `train_test.csv` | **Bác bỏ trên dữ liệu hiện tại (`s02_out.txt`).** Hai bộ lọc giữ trùng khớp tuyệt đối `47,323 / 48,000` dòng (`0` dòng bất đồng) vì nhiễu nhãn trong bộ đề là bội số `4×` / `0.25×` nằm xa cả hai biên. (Sự lệch chỉ nằm ở kiểm tra đầu vào `M2` và rủi ro lạm phát thị trường về sau). |
| Bỏ biến điều hoà năm (`use_harmonics=False`) hoặc giữ lại HGB sẽ sửa được khoảng cách `+$4.41` MAE ở kỳ 4 tháng train (`F1`) | **Bác bỏ (`s04_out.txt`).** Bỏ harmonics làm MAE trên `F1` tăng `+$0.95` (`[+0.74, +1.19]`); thêm HGB chỉ giảm `-$0.73` (`[-1.03, -0.49]`). Nguyên nhân thật của con số `$33.53` ở `f913a36` là nhìn trộm `mi_daily` của lô test (`+$43.27`). |
| Các bản vá P1 ở `b6551c5` làm thay đổi ngầm kết quả nộp bài hoặc dữ liệu biểu đồ tháng 12 | **Bác bỏ (`s01_out.txt`).** Cả 6 tệp xuất ra trùng khớp từng byte SHA-256 với bản đã commit. |

---

## 8. Cập nhật: Kiểm chứng sau khi đóng các phát hiện P0–P2 trên cây làm việc (`s05`)

Sau khi hoàn tất đánh giá trên `b6551c5`, các phát hiện `D1`, `D2`, `G1`, `G2`, `M1`, `M2`, `M3` đã được khắc phục trực tiếp trên cây làm việc của nhánh `v2/bid-ask-forecast` và kiểm chứng tự động qua `s05_post_fix_verification.py` ([s05_out.txt](review_b6551c5_evidence/s05_out.txt)):

| Hạng mục | Thay đổi kỹ thuật | Kết quả kiểm chứng (`s05_out.txt`) |
|---|---|---|
| **D1 (P0)** | `assess_quote` cho phép `p50=None`; `_assess_load` chấm đầy đủ `quote_usd`, `margin_quality_pct`, `floor_usd` trên mọi chuyến thiếu `P50` và tách `p50_envelope_flag` khỏi `quote_envelope_flag` | `1,867 / 1,867` chuyến thiếu `P50` (gồm `1,447` chuyến thành phố mới) được chấm đầy đủ; kịch bản báo giá hợp lệ trong dải đạt `MARGIN_PASS` trên đủ `12,000 / 12,000` chuyến |
| **D2 (P1)** | Thêm chốt chặn `OUTSIDE_MODEL_BAND` theo `[band_lo_90, band_hi_90]`, ngưỡng `min_evidence_weight = 0.10` trong `MarginPolicy`, và làm tròn xuống `ROUND_FLOOR` tới `0.01` điểm % | Báo giá `$629.64` và `$700.00` (tự khai chi phí `$500`) trên `TE-000001` đều bị chặn (`REVIEW / OUTSIDE_MODEL_BAND`); ca cũ 1 năm trả `NO_RESOLVED_CASES`; ca sát dưới 95% hiển thị `94.99%` |
| **M1 (P1)** | Thêm `valid_after = train_max_date_` (`INPUT_DATE_BEFORE_HORIZON`) vào `validate_serving_inputs` và cô lập lỗi theo dòng trong `sales_decisions` / `predict_quotes(strict=False)` | Gọi trực tiếp `model.predict_with_details` cho `2025-10-31` và `2015-01-01` đều trả `REJECTED`; lô 3 dòng có 1 dòng sai ngày vẫn xử lý bình thường 2 dòng hợp lệ |
| **M2 (P2)** | Hợp nhất `src/data_quality.py` dùng chung các ngưỡng vật lý/toạ độ và bộ lọc `6.0-MAD` của `src/contracts.py` | `4/4` dòng đầu vào hỏng (`(0,0)`, `6,000 mi`, `500k lb`, `MI=10.5`) bị từ chối đồng nhất ở cả replay (`0/4`) và serving (`0/4`) |
| **G1 & G2 (P2)** | Bổ sung dòng `Advanced` vào `sales_economics.js` (`quoteScenarios`, `summarizePeriod`), nhúng lại vào trang mitigation, và ghi rõ hướng dẫn chi phí FTL trọn chuyến (`Chi phí tải = 0`) | `14/14` unit test Python, `9/9` test bất biến, `2/2` test JS và smoke test `f02` đều đạt (`mitigation embeds sales_economics.js verbatim: true`) |
| **M3 & Bảo toàn bài nộp** | Đồng bộ `reports/V2.md` và `README.md` (kèm RCA đơn lẻ vs theo lô trên `F1`) | `validation_predictions.csv`, `data/december_chart_inputs.csv`, `.joblib` và `.manifest.json` giữ **trùng từng byte SHA-256** với `b6551c5` |

---

## Phụ lục A. Cách tái lập toàn bộ bằng chứng

Mọi phép đo trong báo cáo này được sinh tự động bằng môi trường khoá phiên bản `.venv` (`Python 3.13.12`, `numpy 2.5.5`, `pandas 2.3.3`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `joblib 1.6.0` theo `requirements.lock`):

```bash
rm -rf /tmp/snap_b6551c5 /tmp/snap_f913a36
mkdir -p /tmp/snap_b6551c5 /tmp/snap_f913a36
git archive b6551c5 | tar -x -C /tmp/snap_b6551c5
git archive f913a36 | tar -x -C /tmp/snap_f913a36

E=reports/review_b6551c5_evidence
.venv/bin/python $E/s01_repro_and_doc_audit.py /tmp/snap_b6551c5 . | tee $E/s01_out.txt
.venv/bin/python $E/s02_decision_gate_and_contract_probes.py /tmp/snap_b6551c5 | tee $E/s02_out.txt
.venv/bin/python $E/s03_sales_desk_and_economics_audit.py /tmp/snap_b6551c5 | tee $E/s03_out.txt
.venv/bin/python $E/s04_forecasting_and_f1_rca.py /tmp/snap_b6551c5 /tmp/snap_f913a36 | tee $E/s04_out.txt
```

| Script / Log | Nội dung kiểm chứng | Mục dùng |
|---|---|---|
| `s01_repro_and_doc_audit.py` / `s01_out.txt` | Chạy sạch `unittest` (10), `test_invariants` (8), 2 test JS, `predict.py`, `score.py`, kiểm tra SHA-256, kiểm toán `V2.md`/manifest/dung lượng tệp | 1, 2, 3.3, 7 |
| `s02_decision_gate_and_contract_probes.py` / `s02_out.txt` | Kiểm tra khoá `NO_HISTORICAL_REFERENCE` trên `1,867` chuyến, ghép cờ `p50_envelope_flag`, cận dưới ngày, nổ batch, bề rộng `PriceEnvelope`, bằng chứng cũ và parity hai gate | 1, 2, 3.1, 3.2, 5, 7 |
| `s03_sales_desk_and_economics_audit.py` / `s03_out.txt` | Thực thi `sales_economics.js` trên tập hỗn hợp, đo độ co giãn trọng lượng FTL (`R² = 0.0388`) so với công thức chi phí tuyến tính theo lb, biên độ đường `Advanced` | 1, 5.1, 5.2 |
| `s04_forecasting_and_f1_rca.py` / `s04_out.txt` | Chẩn đoán VIF lịch, phân rã đối chứng `F1` (`f913a36` lô vs lẻ so với `v2`), `support_check` + `decompose_gap` trên `F4`, và backtest 6 mốc cắt kỳ hạn 1–30 ngày | 1, 2, 4.1, 4.2, 7 |
| `s05_post_fix_verification.py` / `s05_out.txt` | Kiểm chứng tự động sau khi sửa `D1`, `D2`, `G1`, `G2`, `M1`, `M2`, `M3` và đối chiếu SHA-256 bài nộp với `b6551c5` | 8 |

---

## Phụ lục B. Nguồn tham khảo phương pháp

1. Hooker, G., Mentch, L., & Zhou, S. (2021). *Unrestricted permutation forces extrapolation: variable importance requires at least one more model, or there is no free variable importance*. Statistics and Computing, 31(6), 82. https://doi.org/10.1007/s11222-021-10057-z (cơ sở cho `support_check` và phân rã trong miền ở mục 4.2).
2. Diebold, F. X., & Mariano, R. S. (1995) / Harvey, D., Leybourne, S., & Newbold, P. (1997). *Testing the equality of prediction mean squared errors*. International Journal of Forecasting, 13(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4.
3. Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3rd ed.), Ch. 5.10 (Time series cross-validation) & Ch. 6 (Judgmental forecasts). https://otexts.com/fpp3/.
4. NIST/SEMATECH *e-Handbook of Statistical Methods*, Section 6.3.2.3 (CUSUM Control Charts) & Section 8.4.6 (Bayesian Beta-Binomial updating). https://www.itl.nist.gov/div898/handbook/.
