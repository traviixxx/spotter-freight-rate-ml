# Đánh giá và phản biện giải pháp Spotter AI tại commit `f913a36`

**Phạm vi.** Tài liệu đánh giá mã nguồn, model và báo cáo tại commit `f913a36f7a67c39482a774696b4cc059224f3bef` ("Complete Spotter AI Freight Rate Prediction ML Assessment") theo bốn trục: MLOps, DataOps, Thuật toán và Giải thuật. Tiêu chí xuyên suốt là chất lượng của sản phẩm cuối: mức giá đưa cho Salesman.

**Cách hiểu hai trục cuối.** "Thuật toán" là mô hình học máy cùng cách huấn luyện và kiểm định, tức là cách tạo ra con số dự báo. "Giải thuật" là quy trình biến con số dự báo thành giá chào: định nghĩa mục tiêu, dải giá, chốt chặn, hiệu chỉnh và chính sách báo giá.

**Cách kiểm chứng.** Mọi con số dưới đây được đo lại, không lấy từ báo cáo gốc; vài chỗ dẫn lại số của repo thì có ghi nguồn. Tôi trích snapshot của commit ra thư mục riêng, chạy lại đúng các lệnh trong README, nạp artifact đã commit, rồi chạy lại temporal CV với dự đoán từng dòng cho 10 cấu hình ablation và 7 thiết kế holdout thành phố. Script và log nằm trong [critique_f913a36_evidence/](critique_f913a36_evidence/); phụ lục A ghi script nào sinh ra con số nào.

**Giới hạn.** Dữ liệu là dữ liệu tổng hợp của bài assessment và `validation.csv` không có nhãn. Mọi sai số ngoài mẫu dưới đây vì vậy được đo trên 4 fold trong giai đoạn 01–10/2025; không con số nào là sai số thật của tháng 11–12.

**Quy ước.** MAPE là sai số phần trăm tuyệt đối trung bình. Bias là trung bình của `dự báo / thực tế − 1`; bias âm nghĩa là model báo thấp hơn thị trường. "Ngoài mẫu" nghĩa là dự báo cho giai đoạn sau mốc train. "đ.%" là điểm phần trăm.

---

## 1. Kết luận

Giải pháp mạnh ở đúng chỗ đề bài chấm điểm, và yếu ở chỗ quyết định chất lượng giá khi đến tay Salesman.

- **Độ chính xác điểm đã sát trần của dữ liệu.** Nhiễu không thể giảm, đo độc lập với model từ 454 cặp load cùng tuyến, cùng ngày, cùng loại xe, là σ ≈ 1.45%. Model đạt 1.57% ngoài mẫu (MAPE 1.26%). Về lý thuyết chỉ còn khoảng 14% phương sai sai số có thể cải thiện. Đầu tư thêm vào model (mạng nơ-ron, GBDT lớn hơn) gần như không còn lợi.
- **Kết quả tái lập hoàn toàn.** Chạy lại lệnh trong README trên bản sao sạch cho file dự báo trùng từng byte và SHA-256 của model trùng với bản đã commit.
- **Giá đến tay Salesman vẫn có thể sai lớn, vì các lý do nằm ngoài độ chính xác trung bình.** Ba báo giá trong file đã nộp thấp hơn khoảng 24% so với giá của load tương đương. Từ 01/01, mọi báo giá sẽ rơi 9% qua đêm. Đầu vào sai được định giá mà không cảnh báo. Sai số hệ thống lớn dần theo thời gian kể từ mốc train.
- **Độ phức tạp của model chưa được chứng minh.** Mô hình tuyến tính có sẵn trong repo, sau khi chỉnh hai siêu tham số, đạt MAPE bằng hybrid (1.260% so với 1.258%), ngang hoặc tốt hơn hybrid ở 3 trên 4 fold và train nhanh hơn khoảng 100 lần.
- **Ba việc đáng làm nhất**, theo thứ tự: (1) chốt chặn giá và sửa hai lỗi cấu trúc của tầng tuyến tính; (2) trả dải giá theo nhóm tin cậy và hiệu chỉnh mức giá bằng dữ liệu thực tế quay về; (3) đặt hợp đồng dữ liệu cho đầu vào và cho `market_index`.

### Tác động đo được lên giá cho Salesman

| # | Vấn đề | Trục | Mức sai giá đo được | Báo giá bị ảnh hưởng | Mục |
|---|---|---|---|---|---|
| 1 | "Xu hướng" mã hoá bằng ngày-trong-năm | Thuật toán | −9.04% qua đêm 31/12 → 01/01 | Mọi báo giá sau 31/12 | T3 |
| 2 | Đầu vào sai vẫn ra giá | DataOps | Loại xe lạ: −7% đến −11%; index sai đơn vị: ×2.6; `distance=0`: $0 | Mọi request lỗi | D3 |
| 3 | Tầng tuyến tính ngoại suy sai khi hình học bất thường | Thuật toán | −24% | 3 trên 12,000 báo giá đã nộp | T1 |
| 4 | `market_index` cũ hoặc thiếu | DataOps | Index trễ 1 ngày: 1.13% trung bình, p95 1.75%. Bộ dự báo dự phòng: 0.4% đến 9% tuỳ mốc train | Mọi báo giá online | D4, M2 |
| 5 | Sai số hệ thống tăng theo horizon | Giải thuật | −0.03% tuần 1 → −0.50% tuần 9 | Toàn bộ sổ giá, cùng chiều: $87K ở 0.3%, $261K ở 0.9% trên $29M | G4 |
| 6 | Thiếu `weight` | DataOps, Giải thuật | MAPE 2.20% so với 1.25%; 28% số báo giá lệch trên 3% | 165 load validation | G5 |
| 7 | Không có dải giá và mức tin cậy | Giải thuật | Dải 90% thực tế: ±2.7%, ±3.1% với thành phố mới, ±4.4% khi thiếu weight | Mọi báo giá | G2 |
| 8 | Độ phức tạp không tạo giá trị | Thuật toán, MLOps | 0 (không đổi chất lượng) | Không | T2, T4 |

---

## 2. Đối chiếu các tuyên bố trong repo với kết quả đo lại

| Tuyên bố | Nguồn | Kết quả kiểm chứng |
|---|---|---|
| RMSE trung bình 4 fold $43.15, MAPE 1.26% | README, `validation_metrics.json` | **Đúng.** Tái lập chính xác: 48.93 / 41.14 / 41.07 / 41.46 |
| Kết quả nộp tái lập được | README | **Đúng.** File dự báo trùng từng byte, SHA model trùng |
| 677 nhãn hỏng (1.4%) | Báo cáo | **Đúng.** 337 thấp + 340 cao. Kiểm toán độc lập: 609/609 đúng, 0 báo nhầm, 0 bỏ sót (mục 4) |
| "Two-stage denoising" | Báo cáo, `model.py` | **Tầng 2 gần như vô tác dụng.** Lọc MAD chỉ loại thêm 1 dòng trong 48,000 |
| `quote_signal` tương quan +0.48 / −0.47 với RPM | README, báo cáo | **Đánh giá thấp.** Trên dòng nhãn sạch là ±0.993 đến ±0.997: nó là bản sao của nhãn (D1) |
| `quote_signal` thành nhiễu trong validation, `r = +0.01` với RPM | README | **Kết luận đúng, con số không tính được như mô tả.** Validation không có `posted_rate` nên không có RPM thật. Với RPM dự báo, tương quan là −0.009; +0.01 trùng với tương quan giữa `quote_signal` và `distance` (0.011) |
| `abs(weight)` sửa đúng weight âm | Báo cáo | **Đúng.** MAPE 1.28% so với 1.25% của dòng bình thường |
| Điền `market_index` thiếu bằng trung bình ngày | Báo cáo | **Đúng.** MAPE 1.27% so với 1.26% |
| Leave-one-city-out R² 95.4% / 97.6% | Báo cáo | **Không có code tính.** Tôi tính lại được 95.9% / 98.0% |
| RMSE thành phố chưa thấy $56.56 | `validation_metrics.json` | **Đúng cho một thiết kế.** Qua 7 thiết kế: $42.53 đến $66.05; MAPE ổn định 1.43% đến 1.56% |
| Hybrid ($43.15) tốt hơn "Structural Ridge + TPS + LaneEB" ($45.20) | Bảng so sánh model trong báo cáo, `validation_metrics.json` | **Chỉ đúng với cấu hình đã commit** (chênh 4.5%). Còn 1.1% khi tầng tuyến tính được chỉnh đúng, và khi đó mô hình tuyến tính ngang hoặc tốt hơn ở 3/4 fold (T2) |
| "Duan's smearing bias correction" | README | **Vô tác dụng.** Hệ số là 1.00011 |
| "Empirical Bayes (James–Stein)" | README | **Không ước lượng từ dữ liệu.** `k=6.0` viết cứng; giá trị ước lượng được là khoảng 2.9 |
| Trend và EOQ ramp là cần thiết | Báo cáo | **Đúng.** Bỏ trend: RMSE +$18.09. Bỏ EOQ: +$83.35 |
| "$847.84 (Dec 7 weekend trough)" | Báo cáo PDF | **Sai.** $847.84 là giá ngày 01/12; ngày 07/12 là $850.65 |
| Dải dự báo "$154.67–$7,151.16" | Báo cáo PDF | **$154.67 là báo giá lỗi** (thấp 24%), được in như giá trị nhỏ nhất bình thường |
| "raw temporal MAE … to $85.0+" | Báo cáo PDF | **Lệch với bảng cùng trang**: $84.80 |
| "$69" và "$96" cho GBDT và Random Forest | `Loom_Walkthrough_Guide.md` | **Lệch với JSON**: $68.12 và $95.14 |

---

## 3. MLOps

**Nhận định.** Tái lập ở mức rất tốt cho một bài assessment. Nhưng chưa có lớp nào giữ cho giá đúng sau thời điểm nộp: không test, không metadata trên artifact, không vòng phản hồi.

**Điểm mạnh đã kiểm chứng.**

- `python train.py`, `python predict.py`, `python score.py` trên bản sao sạch cho `validation_predictions.csv` và `december_chart_inputs.csv` trùng từng byte với bản đã commit. SHA-256 của model cũng trùng.
- Dự đoán từng load mất 28 ms, đủ cho báo giá online. Train toàn bộ mất khoảng 20 giây.
- Một lưu ý: tính tái lập phụ thuộc thứ tự dòng, vì K-fold bên trong chia theo vị trí. Train lại trên cùng dữ liệu nhưng xáo dòng làm giá đổi trung bình 0.10%, tối đa 1.40%.

### M1. Không có test, nên ba lỗi giá lớn đã lọt vào bản nộp

Commit không có file test hay CI nào; `.gitignore` có `.pytest_cache/` nhưng không có test đi kèm. Hệ quả đo được: báo giá $154.67 (thấp 24%) nằm trong file nộp và còn được in trong báo cáo; vách −9.04% ngày 01/01; `distance=0` trả về $0.00. Mỗi lỗi bắt được bằng một test bất biến về giá.

**Đề xuất.** Thêm khoảng 10 test bất biến chạy trong CI: (a) RPM dự báo nằm trong envelope lịch sử theo loại xe và khoảng cách; (b) giá liên tục qua ranh giới năm khi đầu vào không đổi; (c) đầu vào không hợp lệ bị từ chối chứ không được định giá; (d) cùng một load cho cùng một giá bất kể batch.

### M2. Suy luận không idempotent: giá của một load phụ thuộc các load khác trong batch

`mi_daily` là trung bình `market_index` của chính batch đang chấm khi có ít nhất 5 load cùng ngày; nếu ít hơn, model dùng bộ dự báo harmonic ([features.py L142–145](../src/features.py#L142-L145)). Salesman xin một báo giá đơn lẻ sẽ đi đúng nhánh dự phòng này.

Đo trên artifact đã commit: cùng một load ngày 10/12 được định giá $1,942.30 trong batch 4 dòng và $1,938.65 trong batch 5 dòng. Trên 1,500 load validation, chấm riêng lẻ lệch so với chấm cả file trung bình +0.14%, tối đa 0.66% ($33).

Mức lệch này nhỏ chỉ vì bộ dự báo tình cờ đúng cho tháng 11–12. Bảng dưới là sai số 2 tháng tới của chính bộ dự báo đó khi fit ở các mốc khác. Cột cuối là mức giá lệch của một request không kèm index, như file biểu đồ tháng 12. Request có kèm index của riêng nó chịu khoảng 40% mức này, vì chỉ số hạng `mi_daily` bị thay.

| Fit đến | Dự báo cho | Lệch index trung bình | Giá lệch khi request không kèm index |
|---|---|---:|---:|
| 30/04 | tháng 5–6 | +0.447 | +8.95% (ngày tệ nhất 18.7%) |
| 30/06 | tháng 7–8 | −0.041 | −0.81% |
| 31/07 | tháng 8–9 | −0.038 | −0.77% |
| 31/08 | tháng 9–10 | −0.127 | −2.55% |
| 31/10 (artifact đã nộp) | tháng 11–12 | +0.018 | +0.37% |

Biểu đồ tháng 12 dựa hoàn toàn vào bộ dự báo này. Nó đúng (lệch trung bình −0.30% so với khi dùng index thật của tháng 12 trong `validation.csv`) nhưng commit chưa từng kiểm tra điều đó, dù dữ liệu để kiểm tra đã có sẵn.

**Đề xuất.** Tách `market_index` thành snapshot theo ngày có phiên bản và truyền vào như một tham số. Model không tự suy ra giá trị này từ batch.

### M3. Artifact không mang thông tin để tự bảo vệ

File joblib là pickle của class `src.model.HybridFreightRateModel`. Nó không ghi mốc train (31/10/2025), hash dữ liệu, git SHA, phiên bản thư viện hay metrics. Nó được tạo bằng scikit-learn 1.9.1: nạp trên phiên bản này không có cảnh báo lệch phiên bản, và train lại trên Python 3.13, numpy 2.5.5 cho file trùng từng byte. Trong khi đó `requirements.txt` chỉ ràng buộc `scikit-learn>=1.5,<2` và không có lock file.

Hai hệ quả trực tiếp cho giá. Model trả giá cho ngày 31/12/2027 ($939.87) mà không cảnh báo. Residual ngoài mẫu bị bỏ sau khi fit, chỉ giữ lại một số vô hướng `smearing_`, nên artifact không thể sinh dải giá.

**Đề xuất.** Lưu manifest cùng artifact (mốc train, hash dữ liệu, git SHA, phiên bản thư viện, metrics theo nhóm, phân vị residual ngoài mẫu). Từ chối hoặc gắn cờ ngày vượt quá mốc train một khoảng định trước.

### M4. Số liệu trong tài liệu được chép tay và đã lệch khỏi nguồn

Bốn chỗ lệch nằm ở bảng mục 2: "Dec 7" ([generate_report.py L516](../src/generate_report.py#L516)), "$85.0+" ([L394](../src/generate_report.py#L394)), "95.4% / 97.6%" ([L419](../src/generate_report.py#L419)) và "$69 / $96" trong Loom guide. Thêm vào đó là `r = +0.01` trong README. Ngoài ra `generate_report.py` cần `python-docx` và `reportlab`, cả hai không có trong `requirements.txt`, nên môi trường dựng theo README không tái tạo được báo cáo.

**Đề xuất.** Mọi con số trong README, Loom guide và báo cáo sinh ra từ `validation_metrics.json`. Bổ sung hai dependency và lock file.

### M5. Không có vòng phản hồi, trong khi đây là đòn bẩy lớn nhất còn lại

Sai số hệ thống tăng theo từng tuần sau mốc train (số liệu ở G4). Một phép hiệu chỉnh mức đơn giản, nhân giá hôm nay với trung bình residual của 7 ngày gần nhất, giảm RMSE $1.55 (3.6%). Để so sánh: tầng GBDT đóng góp $2.05 trong cấu hình đã commit và chỉ còn $0.49 khi tầng tuyến tính được chỉnh đúng (T2). Phép hiệu chỉnh cần giá thực tế quay về hệ thống, và commit không có đường nào cho việc đó.

**Đề xuất.** Dựng pipeline đưa giá thực tế về, job hiệu chỉnh mức hằng ngày, và cảnh báo khi |bias 7 ngày| vượt ngưỡng (gợi ý 0.5%).

### M6. Quy trình chọn model chưa ghi lại và chưa tính chi phí vận hành

Commit không có code hay log tuning; siêu tham số là hằng số trong chữ ký hàm ([model.py L36–40](../src/model.py#L36-L40)). `validation_metrics.json` bị ghi đè mỗi lần chạy, không có run ID. Tiêu chí chọn "RMSE trung bình thấp nhất" bỏ qua chi phí: hybrid cần 58 giây cho 4 fold, mô hình tuyến tính tương đương về chất lượng cần 0.5 giây (T2).

**Đề xuất.** Áp dụng champion/challenger với tiêu chí gồm bias theo horizon, độ phủ dải giá, thời gian train và khả năng giải thích, bên cạnh RMSE.

### M7. Một dòng lỗi làm hỏng cả batch, và thông báo lỗi gây hiểu nhầm

Một dòng có `distance=NaN` hoặc ngày sai định dạng làm cả batch dừng với exception; với file validation là cả 12,000 dòng. Khi dự báo ra NaN (ví dụ thành phố lạ thiếu toạ độ), `predict.py` báo "Failed to match N load_id values in template" ([predict.py L66–68](../predict.py#L66-L68)), tức là chỉ sai nguyên nhân. `predict.py` cũng mặc định ghi đè chính file đầu vào `data/december_chart_inputs.csv` ([predict.py L36–44](../predict.py#L36-L44)).

---

## 4. DataOps

**Nhận định.** Giải pháp phát hiện đúng bốn vấn đề chất lượng dữ liệu và xử lý đúng cả bốn; tôi đã kiểm chứng từng cái. Điểm yếu là chẩn đoán gốc rễ của `quote_signal` chưa tới nơi, mọi quy tắc nằm lẫn trong code model dưới dạng hằng số, và không có hợp đồng dữ liệu cho đầu vào lúc phục vụ.

**Điểm mạnh đã kiểm chứng.**

- **Bộ lọc nhãn hỏng chính xác tuyệt đối trên phần kiểm toán được.** Dùng `quote_signal` làm nguồn đối soát độc lập trong 9 tháng: cả 609 dòng bị lọc đều là nhãn hỏng thật, không có dòng nào bị lọc nhầm, không có dòng hỏng nào bị bỏ sót. 68 dòng của tháng 8 không kiểm toán được bằng cách này.
- **`abs(weight)` là đúng.** Dòng weight âm sau khi sửa có MAPE 1.28%, tương đương 1.25% của dòng bình thường.
- **Điền `market_index` theo trung bình ngày không làm mất độ chính xác.** MAPE 1.27% so với 1.26%.
- Dữ liệu không có dòng trùng, không thiếu ngày, toạ độ mỗi thành phố nhất quán giữa train và validation.

### D1. `quote_signal` không phải "feature trôi" mà là bản sao của nhãn

Báo cáo mô tả `quote_signal` là feature có tương quan đổi dấu (+0.48 / −0.47). Trên các dòng nhãn sạch, quan hệ đó gần như tất định:

| Tháng | Quan hệ đo được | Tương quan với RPM |
|---|---|---:|
| 1, 2, 3, 6, 9 | `quote_signal = rpm`, sai số 0.022 | +0.996 đến +0.997 |
| 4, 5, 7, 10 | `quote_signal = 4.15 − rpm`, sai số 0.030 | −0.993 đến −0.994 |
| 8, và toàn bộ validation | Nhiễu: trung bình 2.05, độ lệch chuẩn 0.22 | −0.02 (tháng 8) |

Con số ±0.48 trong báo cáo thấp như vậy vì tương quan được tính khi dữ liệu còn nhãn hỏng. Với chính các dòng nhãn hỏng, `quote_signal` vẫn mã hoá giá gốc: giá suy ra từ nó bằng 1.00 lần giá model dự báo (p5–p95: 0.97–1.03), trong khi nhãn ghi nhận lệch 0.17–0.44 lần hoặc 2.2–5.4 lần.

Quyết định loại bỏ là đúng. Bài học quy trình thì khác với điều báo cáo rút ra. Đây là rò rỉ nhãn qua một trường sinh ra sau khi có kết quả. Phép thử "tương quan có ổn định không" không bắt được loại lỗi này: một trường rò rỉ nhưng ổn định sẽ lọt qua và làm metric đẹp giả tạo.

**Đề xuất.**

- Với mọi cột, ghi rõ thời điểm giá trị có sẵn so với thời điểm báo giá trước khi cho phép dùng làm feature.
- Thêm phép thử "quá tốt để là thật": một cột đơn lẻ giải thích trên 95% phương sai của nhãn trong một lát thời gian thì bị chặn chờ rà soát.
- Chạy EDA sau bước lọc nhãn, không phải trước.
- Giữ `quote_signal` trong pipeline chất lượng dữ liệu như nguồn đối soát nhãn độc lập. Chính nó cho phép kiểm toán bộ lọc ở trên.

### D2. Bộ lọc nhãn dùng ngưỡng tuyệt đối sẽ tự xoá dữ liệu đúng khi thị trường đi lên

Dải `1.30 < RPM < 3.80` đúng hôm nay vì hai ngưỡng rơi vào khoảng trống của phân phối: RPM hợp lệ trong train nằm từ 1.576 đến 3.572. Nhưng khoảng dư phía trên chỉ 6.4%. Chính model đã dự báo tới 3.785 $/mile cho một load validation, cách ngưỡng 0.4%.

Với xu hướng +7%/năm và phụ phí cuối quý tới +7.8%, các load short-haul Reefer và Flatbed hợp lệ ở những cuối quý tới có thể vượt 3.80, và khi đó bị xoá như nhãn hỏng lúc retrain. Model sẽ bị kéo thấp ở đúng phân khúc giá cao nhất.

Một phép lọc theo residual không cần ngưỡng tuyệt đối: ngưỡng 6 MAD trên residual của tầng tuyến tính gắn cờ đúng 677 dòng đó, không thừa không thiếu. Khoảng cách phân tách rất lớn: residual nhỏ nhất của dòng hỏng là 79%, lớn nhất của dòng sạch là 14%.

Ba điểm phụ: tầng lọc MAD hiện tại chỉ loại thêm 1 dòng; ngưỡng 1.30 / 3.80 bị lặp ở hai file ([train.py L27](../train.py#L27), [model.py L204](../src/model.py#L204)); các dòng bị loại không được ghi lại ở đâu.

**Đề xuất.** Thay ngưỡng tuyệt đối bằng lọc residual. Đặt hằng số ở một nơi. Ghi các dòng bị loại vào bảng quarantine kèm lý do.

### D3. Không có hợp đồng đầu vào: giá trị sai vẫn ra giá

Thử trên một load Flatbed 331 dặm, giá đúng $857.55:

| Đầu vào | Kết quả |
|---|---|
| `equipment` = "Step Deck", "Power Only", "dry van" hoặc rỗng | $797.87, tức là được định giá như Dry Van (Reefer thật: $897.21) |
| `market_index` = 9.0 (sai đơn vị) | $2,251.24, gấp 2.6 lần |
| `weight` = 480,000 lb (gấp khoảng 10 lần mức trần 47,500 lb trong dữ liệu) | $790.90, thấp 7.8% |
| `distance` = 0 | $0.00 |
| `distance` âm, hoặc thành phố lạ thiếu toạ độ | NaN |
| Toạ độ pickup = (0, 0) | $497.67 |
| Ngày 31/12/2027 | $939.87 |

Không trường hợp nào có cảnh báo.

**Đề xuất.** Đặt lớp kiểm tra trước model với ba kết cục rõ ràng: nhận, nhận kèm cờ, hoặc từ chối kèm lý do. Danh mục `equipment`, khoảng giá trị của `weight`, `distance`, `market_index` và toạ độ đều thuộc hợp đồng này.

### D4. Độ mới của `market_index` quan trọng ngang toàn bộ sai số của model

Giá co giãn 0.20 theo index (log-giá trên một đơn vị index), và index dao động ±0.1 trong tuần. Hệ quả khi dùng giá trị cũ:

| Index dùng lúc báo giá | Giá lệch trung bình | p95 | Tối đa |
|---|---:|---:|---:|
| Của ngày hôm trước (D−1) | 1.13% | 1.75% | 4.42% |
| Của 2 ngày trước | 2.03% | 3.17% | 6.16% |
| D−1 có hiệu chỉnh theo thứ trong tuần | 0.08% | 0.14% | — |

Sai số 1.13% do index trễ một ngày gần bằng MAPE 1.26% của cả model. Commit coi index là có sẵn và đúng tại thời điểm dự báo. Điều đó đúng với file validation, chưa chắc đúng khi Salesman báo giá.

**Đề xuất.** Đặt yêu cầu về độ mới và phiên bản cho nguồn index. Khi buộc phải dùng giá trị cũ, áp dụng hiệu chỉnh theo thứ trong tuần.

### D5. Tỷ lệ lỗi dữ liệu tăng 2.3 lần tại ranh giới train/validation mà không được theo dõi

| Lỗi | Train | Validation | Tỷ lệ tăng |
|---|---:|---:|---:|
| Thiếu `weight` | 0.63% | 1.38% | 2.2× |
| `weight` âm | 0.61% | 1.21% | 2.0× |
| Thiếu `market_index` | 0.78% | 2.08% | 2.7× |
| Ít nhất một lỗi | 2.00% | 4.62% | 2.3× |

Trong train, tỷ lệ theo tháng dao động 1.6% đến 2.4%; trong validation là 4.66% (tháng 11) và 4.57% (tháng 12). Báo cáo chỉ nêu số đếm tuyệt đối nên không thấy bước nhảy này. Tác động lên MAPE tổng không đáng kể (+0.007 đ.%), nhưng rủi ro ở từng báo giá thì có thật (G5).

**Đề xuất.** Theo dõi tỷ lệ lỗi dữ liệu theo tuần như một chỉ số drift. Gắn cờ trên từng báo giá đã bị điền hoặc sửa giá trị.

### D6. Không kiểm tra nhất quán hình học

Circuity (quãng đường chia cho khoảng cách chim bay) có trung vị 1.18. Dữ liệu có các cặp thành phố với circuity 9.6 (New Orleans–Shreveport, cách nhau 7 dặm chim bay) và 70 (Allentown–New York, cách nhau 0.9 dặm; quãng đường bị sàn ở 70). Có 22 dòng train và 16 dòng validation với circuity trên 2. Pipeline tính circuity nhưng không dùng nó để kiểm tra. Đây là nguồn gốc dữ liệu của lỗi −24% ở T1.

**Đề xuất.** Gắn cờ load có circuity ngoài khoảng 1.0 đến 2.0 và chuyển sang nhánh xử lý riêng.

---

## 5. Thuật toán

**Nhận định.** Thiết kế đúng hướng cho hai dịch chuyển phân phối (thời gian và không gian) và đã ở sát sàn nhiễu. Phản biện chính: độ phức tạp vượt quá bằng chứng, tầng tuyến tính có hai lỗi cấu trúc gây sai giá lớn, và kiểm định chưa đo đúng rủi ro mà Salesman gánh.

**Điểm mạnh đã kiểm chứng.**

- **Giá trị so với cách làm thủ công là rõ ràng.** MAPE ngoài mẫu trung bình 4 fold: bảng tra RPM theo loại xe và khoảng cách 4.33%; hồi quy 7 feature 3.34%; GBDT thuần 2.05%; hybrid 1.26%.
- **Xử lý thành phố mới tốt và ổn định.** Qua 7 thiết kế holdout, MAPE trên load qua thành phố chưa thấy là 1.43% đến 1.56%, so với 1.93% đến 2.55% của mô hình tuyến tính không có nội suy không gian. Phần lớn mức cải thiện đến từ bước nội suy: ở thiết kế gốc, `validation_metrics.json` ghi 2.05% khi không nội suy, 1.50% khi có nội suy và 1.45% khi thêm GBDT.
- **Sai số có phân phối chuẩn, không có đuôi dày.** P90 = 2.6%, P99 = 4.1%, lớn nhất 7.5%; 5.8% số báo giá lệch trên 3%.

### Đóng góp của từng thành phần

Chênh lệch so với model đã commit khi bỏ từng thành phần, trên 4 fold, kèm khoảng tin cậy 95% (bootstrap theo ngày, ghép cặp theo load):

| Bỏ thành phần | RMSE tăng | MAPE tăng |
|---|---:|---:|
| Phụ phí cuối quý (EOQ ramp) | +$83.35 [76.88, 89.38] | +2.78 đ.% |
| Trend và harmonic theo năm | +$18.09 [16.64, 19.56] | +0.61 đ.% |
| Hiệu chỉnh theo tuyến (Lane EB) | +$3.33 [3.12, 3.53] | +0.103 đ.% |
| GBDT residual | +$2.05 [1.80, 2.31] | +0.036 đ.% |
| `hav` và `log(hav)` trong tầng tuyến tính | +$0.27 [0.18, 0.37] | +0.003 đ.% |
| Hai trong ba seed GBDT | +$0.17 [0.11, 0.23] | +0.005 đ.% |
| Lọc MAD tầng 2 | Loại 1 trên 48,000 dòng | — |
| Duan smearing | Hệ số 1.00011 | — |

Hiệu chỉnh theo tuyến là phần bổ sung có giá trị nhất sau mô hình nền, hơn cả GBDT.

### T1. Tầng tuyến tính ngoại suy sai khi hình học bất thường: ba báo giá thấp 24%

Ba load Allentown ↔ New York trong `validation_predictions.csv` (`TE-002908`, `TE-006059`, `TE-006506`) được định giá $154.67, $160.12 và $155.06 cho 70 dặm, tức 2.21–2.29 $/mile. 35 load không quá 80 dặm còn lại trong validation đều được định giá từ 2.73 $/mile trở lên. Giá thực tế trung vị của load Dry Van không quá 75 dặm trong train là $206.97.

Nguyên nhân là số hạng `log(hav)` ([features.py L200–201](../src/features.py#L200-L201)). Nó đồng tuyến với khoảng cách (tương quan 0.970 với `sqrt(d)`) nên hệ số của nó gánh một phần hiệu ứng khoảng cách. Với load 70–80 dặm bình thường nó đóng góp +0.29 log-đơn vị. Với cặp thành phố cách nhau 0.9 dặm, `hav_safe` bị chặn ở 1 nên đóng góp bằng 0, và giá mất khoảng 25%. Tầng GBDT không cứu được: trên ba load này nó chỉ dịch giá −0.01% đến −0.36%.

Bỏ `hav` và `log(hav)` khỏi tầng tuyến tính (cây vẫn giữ chúng, và cây thì bị chặn) cho kết quả:

| | Như commit | Bỏ `hav` khỏi tầng tuyến tính |
|---|---:|---:|
| Ba báo giá Allentown ↔ New York | $154.67 / $160.12 / $155.06 | $202.15 / $209.51 / $203.54 |
| 11,997 báo giá còn lại | — | Đổi trung bình 0.10%, tối đa 1.74% |
| RMSE trung bình 4 fold | $43.15 | $43.42 |

So với giá sau khi sửa, ba báo giá đã nộp thấp hơn 23.5% đến 23.8%.

**Đề xuất.** Bỏ hai số hạng này khỏi tầng tuyến tính. Đây là thay đổi hai dòng, đổi lấy 0.6% RMSE.

### T2. Mô hình tuyến tính chỉnh đúng hai tham số đạt chất lượng của hybrid

| Cấu hình | RMSE trung bình | MAPE | F1 | F2 | F3 | F4 | Thời gian fit 4 fold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ridge + TPS + Lane EB như commit (`alpha=1`, `k=6`) | $45.20 | 1.293% | 53.14 | 42.64 | 42.15 | 42.85 | 0.6 s |
| Ridge + TPS + Lane EB, `alpha=0.1`, `k=3` | $43.64 | 1.260% | 52.33 | **41.10** | **40.24** | **40.88** | 0.5 s |
| Hybrid như commit | $43.15 | 1.258% | **48.93** | 41.14 | 41.07 | 41.46 | 58.5 s |

Chênh lệch còn lại là $0.49 [0.27, 0.71], và đến hoàn toàn từ F1, fold chỉ có 4 tháng dữ liệu train. Ở ba fold có từ 6 tháng trở lên, mô hình tuyến tính ngang hybrid (F2) hoặc tốt hơn (F3, F4). Model cuối train trên 10 tháng, nên chế độ liên quan là ba fold sau.

Nguyên nhân nằm ở cách dùng Ridge ([model.py L67–71](../src/model.py#L67-L71)). Một `alpha=1.0` áp cho các cột không chuẩn hoá có độ lệch chuẩn chênh nhau 410,000 lần. Cột `1/d` (độ lệch chuẩn 0.0015) bị triệt tiêu hoàn toàn và spline cho khoảng cách ngắn bị co mạnh. MAPE của load dưới 300 dặm là 1.43% với `alpha=1` và 1.33% với `alpha=0.1`, bằng đúng mức của hybrid. Một phần việc của GBDT là bù cho tầng 1 bị chỉnh sai.

Lưu ý về độ tin cậy: tôi chọn `alpha` và `k` trên chính 4 fold này, với lưới thô và chỉ hai tham số, nên $43.64 có thể hơi lạc quan. Cần xác nhận bằng nested CV trước khi đổi champion. Chiều ngược lại cũng đáng nói: việc `alpha=1.0` kém tối ưu cho thấy siêu tham số của commit không bị chỉnh quá khớp vào các fold, tức là con số $43.15 đáng tin.

**Đề xuất.** Chuẩn hoá feature trước Ridge, ước lượng `k` từ dữ liệu, và dùng mô hình tuyến tính làm champion hoặc ít nhất là phương án dự phòng giải thích được.

### T3. Trục thời gian mã hoá theo ngày-trong-năm tạo vách −9.04% vào 01/01

Số hạng xu hướng là `doy / 365` ([features.py L228](../src/features.py#L228)), với hệ số +7.0%/năm. Vì `doy` quay về 1 mỗi năm, cùng một load với cùng `market_index` và cùng thứ trong tuần được định giá $880.79 ngày 31/12 và $801.20 ngày 01/01. Trong mức rơi này, −6.8% là do xu hướng tự reset và −2.4% là do phụ phí cuối quý kết thúc. Phần sau có cơ sở: ở cả ba cuối quý trong train, mức giá sau khi khử ảnh hưởng của index, khoảng cách và loại xe rơi 2.6 đến 3.5 đ.% từ 10 ngày cuối tháng sang 10 ngày đầu tháng kế tiếp. Phần trước không có cơ sở nào: nó ngầm giả định mức giá ngày 01/01/2026 quay về bằng 01/01/2025.

Cửa sổ chấm điểm của đề bài kết thúc đúng 31/12, nên lỗi này không ảnh hưởng điểm số. Với hệ thống báo giá thật, nó cách ngày cuối của validation đúng một ngày.

Hai giả định khác trong trục thời gian nên được nêu rõ cho người dùng giá:

- **Xu hướng được ngoại suy tuyến tính.** Với cùng load và cùng index, mức giá của model cho tháng 11 cao hơn tháng 10 là 0.9%, tháng 12 là 2.6%. Mức trung bình tháng 12 vượt cả ngày cao nhất trong 10 tháng train (30/09). Bốn fold xác nhận ngoại suy 2 tháng là hợp lý, nhưng cũng cho thấy nó hụt dần (G4).
- **Phụ phí cuối quý của tháng 12 được suy từ ba quý trước.** Mức phụ phí ngày cuối quý là +2.5% (Dry Van), +4.9% (Reefer), +7.8% (Flatbed). Ba trên ba cuối quý trong train nhất quán, nhưng quý 4 có thể khác vì kỳ nghỉ lễ, và không có dữ liệu nào để kiểm tra.

**Đề xuất.** Dùng số ngày liên tục từ một mốc cố định cho xu hướng; giữ harmonic và EOQ theo chu kỳ. Ghi mốc train vào artifact và giới hạn horizon dự báo.

### T4. Tên gọi "Empirical Bayes" và ba thành phần không tạo giá trị đo được

- **Hệ số co của hiệu chỉnh theo tuyến không được ước lượng.** `lane_shrinkage=6.0` là hằng số ([model.py L38](../src/model.py#L38)). Ước lượng từ phương sai ngoài mẫu cho độ lệch chuẩn giữa các tuyến là 0.85% và trong tuyến là 1.46%, tức `k` tối ưu khoảng 2.9. Phép thử hiệu chuẩn cho hệ số góc 1.19 đến 1.27 ở cả 4 fold: mức hiệu chỉnh đang áp dụng nhỏ hơn mức cần khoảng 20%. Với hybrid, đổi sang `k=3` cải thiện $0.11; với mô hình tuyến tính là $0.45.
- **Duan smearing** có hệ số 1.00011, tức thay đổi $0.24 trên một load $2,200. Nhánh Random Forest còn viết cứng `1.0002` ([model.py L238](../src/model.py#L238)).
- **Tầng lọc MAD** loại 1 dòng.
- **Ba seed GBDT** cải thiện $0.17 so với một seed, đổi lấy gấp ba thời gian train tầng 2.

**Đề xuất.** Ước lượng `k` từ dữ liệu. Bỏ ba thành phần còn lại, hoặc giữ nhưng không trình bày chúng như điểm mạnh.

### T5. Kiểm định chưa đo thứ Salesman cần

- **Không báo cáo bias theo horizon.** Bốn metric trong `train.py` đều là trung bình; sai số hệ thống lớn dần theo tuần (G4) không hiện ra ở đâu.
- **Holdout thành phố là một bộ 8 thành phố chọn tay** ([train.py L95–104](../train.py#L95-L104)), cả 8 đều nằm bên trong bao lồi của các thành phố còn lại. Qua 7 thiết kế, RMSE dao động $42.53 đến $66.05 (trung bình $53.90, độ lệch chuẩn $9.18), chủ yếu vì cơ cấu quãng đường khác nhau. Con số đơn lẻ $56.56 không sai nhưng thiếu khoảng bất định; MAPE là chỉ số ổn định hơn.
- **Rủi ro ngoại suy không gian chưa được thử.** Khi giữ lại 8 thành phố ở rìa bao lồi, 7 thành phố có |bias| dưới 0.3%, riêng Reno (cách thành phố gần nhất 344 dặm) có bias +1.45%. Trong validation, Laredo ở đúng tình huống đó: nằm ngoài bao lồi, cách thành phố train gần nhất 230 dặm, có 195 load.
- **R² = 0.9990 không mang thông tin.** Bảng tra RPM đơn giản cũng đạt 0.990, vì giá chủ yếu do khoảng cách quyết định.
- **Metric chỉ tính trên tập đã lọc nhãn.** Theo `validation_metrics.json`, RMSE tháng 9–10 là $41.46 trên tập lọc và $628.27 trên tập gốc. Bộ lọc là đúng (mục 4), nhưng nên nêu cả hai con số và nói rõ điều gì xảy ra nếu nhãn chấm điểm cũng có 1.4% bị hỏng.

### T6. Hiệu ứng thành phố pickup và delivery gần như trùng nhau

Hai vector hiệu ứng cố định có tương quan 0.993 qua 64 thành phố. Model đang ước lượng hai vector và hai mặt nội suy riêng. Gộp thành một hiệu ứng thành phố chung sẽ dùng gấp đôi dữ liệu cho mỗi thành phố, có lợi nhất cho thành phố mới. Tôi chưa kiểm chứng hướng này; đây là giả thuyết đáng thử.

---

## 6. Giải thuật: từ con số dự báo đến giá cho Salesman

**Nhận định.** Giải pháp dừng ở `predicted_rate`, một con số chính xác tới cent. Từ con số đó đến một mức giá Salesman dùng được còn thiếu sáu bước. Mỗi bước đều làm được bằng dữ liệu đang có, và tôi đã đo thử từng bước.

### G1. Mục tiêu dự báo chưa phải mục tiêu của Salesman

Model ước lượng kỳ vọng của `posted_rate`, tức giá đăng. Salesman cần một mức giá chào, và chi phí của chào thấp với chào cao không đối xứng. Với phân phối sai số ngoài mẫu đo được ở fold cuối:

| Mức chào | Hệ số nhân lên dự báo | Xác suất thị trường cao hơn giá chào | Mức hụt trung bình khi chào thấp |
|---|---:|---:|---:|
| P50 | ×1.0017 | 50% | 1.21% |
| P70 | ×1.0097 | 30% | 0.96% |
| P80 | ×1.0146 | 20% | 0.84% |
| P90 | ×1.0209 | 10% | 0.75% |

Trên load trung vị $2,045, mỗi 1% là $20. Hệ số P50 khác 1 vì model báo thấp 0.17% ở fold này.

**Đề xuất.** Kinh doanh quyết định tỷ lệ chi phí giữa chào thấp và chào cao; tỷ lệ đó quy ra phân vị cần chào. Cũng cần xác nhận `posted_rate` là đúng loại giá Salesman cần, chứ không phải giá chốt hay chi phí mua tải.

### G2. Không có dải giá và mức tin cậy

Dòng đầu tiên của file nộp là `857.97`. Con số hàm ý chính xác tới cent, trong khi dải 80% thực tế của load đó là ±$18. Tôi hiệu chuẩn dải giá bằng split-conformal: lấy phân vị của sai số ngoài mẫu ở các fold trước rồi kiểm tra độ phủ trên fold hoặc thiết kế chưa dùng.

| Nhóm tin cậy | Dải 80% | Độ phủ thực | Dải 90% | Độ phủ thực | Số load validation |
|---|---:|---:|---:|---:|---:|
| Chuẩn | ±2.10% | 83.3% | ±2.71% | 92.1% | 10,404 |
| Thành phố mới | ±2.32% | 76.4% đến 80.4% | ±3.06% | 88.1% đến 90.4% | 1,431 |
| Thiếu weight | ±3.34% | 67.7% | ±4.43% | 87.7% | 165 |

Nhóm thiếu weight mới có 110 load để hiệu chuẩn và 65 load để kiểm tra, nên độ rộng của nhóm này chưa ổn định: dải 80% chỉ phủ 67.7%. Nhóm này cần thêm dữ liệu trước khi cam kết độ phủ.

Dải phải tách theo nhóm. Nếu dùng một dải chung ±2.71%, độ phủ thực chỉ còn 58.5% với load thiếu weight và 83% đến 86.5% với load qua thành phố mới.

**Đề xuất.** Trả về giá kèm dải 80% hoặc 90% và nhãn nhóm tin cậy. Lưu phân vị residual ngoài mẫu trong artifact (M3) để làm việc này.

### G3. Không có chốt chặn trước khi giá ra ngoài

Tôi thử một chốt chặn đơn giản trên 12,000 báo giá đã nộp: RPM dự báo phải nằm trong khoảng nhỏ nhất đến lớn nhất của RPM thực tế trong train, với các load cùng loại xe và khoảng cách trong ±10%. Kết quả: 43 báo giá bị gắn cờ (0.36%).

| Loại cờ | Số lượng | Nội dung |
|---|---:|---|
| Dưới envelope | 3 | Đúng ba báo giá Allentown ↔ New York. Không có báo động giả nào ở phía thấp |
| Trên envelope | 21 | Tất cả rơi vào 23–31/12: giá cao hơn mọi giá từng thấy cho load tương đương từ 0.1% đến 3.9%, do cộng dồn xu hướng và phụ phí cuối quý ngoại suy |
| Thiếu dữ liệu so sánh | 19 | Dưới 30 load tương tự trong train, đều là short-haul Flatbed hoặc Reefer |

Nhóm đầu là lỗi. Hai nhóm sau chưa chắc sai, nhưng là nơi model ngoại suy ra ngoài dữ liệu từng thấy, nên cần người xem trước khi gửi khách.

**Đề xuất.** Đưa chốt chặn này vào luồng báo giá. Giá ngoài envelope chuyển sang duyệt thay vì gửi thẳng.

### G4. Sai số hệ thống không được hiệu chỉnh, dù nó chi phối kết quả ở cấp sổ giá

Bias trung bình 4 fold theo tuần kể từ mốc train:

| Tuần | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bias (%) | −0.03 | −0.05 | −0.06 | −0.11 | −0.31 | −0.37 | −0.36 | −0.42 | −0.50 |

Trong tháng thứ hai sau mốc train, bias theo từng fold là −0.91%, +0.10%, −0.44% và −0.33%. Tháng 12 của validation chính là tháng thứ hai. Không có gì bảo đảm dấu của sai số ở tháng 11–12, nhưng độ lớn của bất định về mức giá là cỡ 0.3% đến 0.9%.

Loại sai số này quan trọng hơn vẻ ngoài của nó. Nhiễu ngẫu nhiên triệt tiêu khi cộng qua nhiều load; sai số hệ thống thì không. Tổng 12,000 báo giá validation là $28.96 triệu:

| Nguồn sai số | Ảnh hưởng lên tổng sổ giá |
|---|---:|
| Nhiễu ngẫu nhiên 1.57% mỗi load (1 độ lệch chuẩn) | $4,790 |
| Sai số hệ thống 0.3% | $86,871 |
| Sai số hệ thống 0.6% | $173,741 |
| Sai số hệ thống 0.9% | $260,612 |

Hiệu chỉnh mức giá bằng trung bình residual của các ngày gần nhất, đo trên 4 fold:

| Cách hiệu chỉnh | \|Bias\| trung bình | MAPE | RMSE |
|---|---:|---:|---:|
| Không hiệu chỉnh (như commit) | 0.307% | 1.258% | $43.15 |
| Residual 7 ngày, giá thực tế về sau 1 ngày | 0.022% | 1.216% | $41.60 |
| Residual 7 ngày, giá thực tế về sau 3 ngày | 0.038% | 1.218% | $41.66 |
| Residual 14 ngày, giá thực tế về sau 7 ngày | 0.084% | 1.223% | $41.86 |

Một hệ số nhân mỗi ngày khử gần hết bias và giảm RMSE 3.6%. Khi giá thực tế về trễ một tuần, mức giảm vẫn là 3.0%. Với cửa sổ validation của đề bài thì không áp dụng được vì chưa có nhãn; với hệ thống báo giá thật thì đây là cải thiện lớn nhất còn lại.

**Đề xuất.** Thêm bước hiệu chỉnh mức sau model, cập nhật hằng ngày từ giá thực tế (M5).

### G5. Thông tin có giá trị nhất mà Salesman bổ sung được là `weight`

Khi thiếu `weight`, phương sai sai số tăng gấp 3: MAPE 2.20% so với 1.25%, và 28.3% số báo giá lệch trên 3% so với 5.6%. Lịch sử tuyến cũng có ảnh hưởng nhưng nhỏ hơn: MAPE 1.47% với tuyến chưa có load nào trong train, 1.21% với tuyến có trên 10 load.

**Đề xuất.** Khi thiếu weight, giao diện yêu cầu Salesman nhập trước khi báo giá. Nếu không có, trả dải rộng kèm cờ thay vì một con số trông chắc chắn như mọi con số khác.

### G6. Lời giải thích giá có sẵn nhưng chưa được đưa ra

Tầng 1 là mô hình cộng tính trong không gian log, nên giá là tích của các hệ số: khoảng cách, loại xe (Reefer +12.4%, Flatbed +7.3% so với Dry Van), tải trọng, thị trường, thành phố, lịch (xu hướng, cuối quý, thứ trong tuần). Tầng 2 và tầng 3 chỉ dịch giá trung bình 0.31% và 0.46%. Gần như toàn bộ mức giá vì vậy giải thích được bằng một bảng phân rã ngắn.

**Đề xuất.** Trả bảng phân rã cùng giá. Salesman cần nó để trả lời khách khi bị hỏi vì sao giá hôm nay khác hôm qua.

### Luồng báo giá đề xuất

```text
Yêu cầu báo giá
  → [1] Kiểm tra đầu vào: nhận / gắn cờ / từ chối            D3, D6
  → [2] Lấy snapshot market_index theo ngày, có phiên bản    D4, M2
  → [3] Model: tầng tuyến tính + hiệu chỉnh theo tuyến       T1, T2, T3
  → [4] Hiệu chỉnh mức theo residual 7 ngày gần nhất         G4, M5
  → [5] Chốt chặn RPM envelope: ngoài khoảng → người duyệt   G3
  → [6] Dải giá theo nhóm tin cậy + bảng phân rã lý do       G2, G6
  → [7] Chính sách chào: phân vị theo chi phí thấp/cao       G1
  → Salesman
        └→ giá thực tế quay về bước [4] và về tập train      M5
```

---

## 7. Lộ trình ưu tiên

Xếp theo mức sai giá ngăn được trên mỗi đơn vị công sức.

| Ưu tiên | Việc | Tiêu chí hoàn tất | Mục |
|---|---|---|---|
| **P0** | Bỏ `hav` và `log(hav)` khỏi tầng tuyến tính; thêm chốt chặn RPM envelope | Ba báo giá Allentown ↔ New York về khoảng $200–$210; không báo giá nào dưới envelope | T1, G3 |
| **P0** | Đổi xu hướng sang số ngày liên tục; ghi mốc train vào artifact | Giá 31/12 và 01/01 với cùng đầu vào chỉ lệch đúng phần cuối quý (khoảng −2.5% với Dry Van) | T3, M3 |
| **P0** | Lớp kiểm tra đầu vào với ba kết cục | Bảy trường hợp ở D3 đều bị từ chối hoặc gắn cờ; không còn giá $0 hay NaN | D3, M7 |
| **P0** | Sửa các chỗ lệch số trong README, báo cáo, Loom guide; bổ sung dependency | Mọi con số sinh ra từ `validation_metrics.json` | M4 |
| **P1** | Trả dải giá theo nhóm tin cậy | Độ phủ thực của dải 90% nằm trong 88% đến 93% ở cả ba nhóm | G2 |
| **P1** | Pipeline giá thực tế quay về + hiệu chỉnh mức hằng ngày | \|Bias 7 ngày\| dưới 0.1% trên backtest; cảnh báo khi vượt 0.5% | G4, M5 |
| **P1** | Snapshot `market_index` có phiên bản; hiệu chỉnh theo thứ khi dùng giá trị cũ | Cùng một load cho cùng một giá bất kể batch; sai số do index trễ dưới 0.1% | D4, M2 |
| **P1** | Chuẩn hoá feature trước Ridge; ước lượng `k`; xác nhận bằng nested CV | Mô hình tuyến tính không thua hybrid quá 1% RMSE trên nested CV, rồi quyết định champion | T2, T4 |
| **P2** | Thay ngưỡng RPM tuyệt đối bằng lọc residual; bảng quarantine; một nguồn hằng số | Gắn cờ đúng 677 dòng hiện tại; không phụ thuộc mức giá thị trường | D2 |
| **P2** | Test bất biến về giá trong CI; lock file; manifest cho artifact | Bốn bất biến ở M1 chạy tự động | M1, M3 |
| **P2** | Holdout thành phố lặp lại nhiều thiết kế, có thiết kế rìa bao lồi; báo cáo bias theo tuần | Báo cáo nêu khoảng dao động thay cho một con số | T5 |
| **P2** | Chốt với kinh doanh loại giá mục tiêu và tỷ lệ chi phí chào thấp/cao | Có phân vị chào được phê duyệt | G1 |

---

## 8. Những nghi vấn đã kiểm tra và bác bỏ

Tám điểm tôi ngờ là vấn đề nhưng số liệu không ủng hộ. Ghi lại để không ai mất công kiểm tra lại, và để phân biệt rõ với các phát hiện ở trên.

| Nghi vấn | Kết quả đo |
|---|---|
| Hiệu chỉnh theo tuyến (Lane EB) chỉ đang khớp nhiễu | **Sai.** Đây là phần bổ sung có giá trị nhất: bỏ đi RMSE tăng $3.33. Hệ số góc hiệu chuẩn 1.23, tức còn đang hiệu chỉnh thiếu |
| Cây GBDT nhận `doy` nên sẽ "đóng băng" mức hiệu chỉnh của cuối tháng 10 cho cả tháng 11–12 | **Không đáng kể.** Tác động riêng của `doy` trong tầng 2 chỉ dao động 0.06 đ.%; giá trị đóng băng là +0.04% |
| Biểu đồ tháng 12 sai nhiều vì dùng index dự báo thay cho index thật | **Không.** Lệch trung bình −0.30%, tối đa −0.62%, hình dạng tương quan 0.991. Nhưng đây là may mắn chưa được kiểm tra (M2) |
| Phụ thuộc batch làm giá lệch lớn | **Nhỏ với artifact này**: trung bình 0.15%. Lớn ở các mốc train khác (M2) |
| Dải lọc RPM cắt vào load short-haul hợp lệ | **Không.** Hai ngưỡng nằm trong khoảng trống của phân phối. Rủi ro là ở tương lai (D2) |
| Tỷ lệ lỗi dữ liệu tăng gấp đôi làm metric trên validation xấu đi đáng kể | **Không.** MAPE chỉ tăng 0.007 đ.% khi tính lại theo cơ cấu của validation |
| Thành phố ở rìa bao lồi có sai số lớn hơn hẳn | **Không, xét trung bình.** MAPE 1.50% so với 1.45% của thiết kế gốc. Chỉ một thành phố (Reno) lệch +1.45% |
| Siêu tham số bị chỉnh quá khớp vào 4 fold nên $43.15 lạc quan | **Không có dấu hiệu.** `alpha=1.0` còn kém tối ưu 2.5% trên chính các fold đó |

---

## Phụ lục A. Cách tái lập các con số

Trích snapshot của commit rồi chạy các script với hai tham số: thư mục snapshot và thư mục ghi kết quả trung gian. Chạy từ thư mục gốc của repo, trong môi trường `.venv` của repo.

```bash
mkdir -p /tmp/snap /tmp/out
git archive f913a36f7a67c39482a774696b4cc059224f3bef | tar -x -C /tmp/snap
for s in a01_data_audit a02_artifact_checks a03_internals a04_cv_experiments \
         a05_analyze a06_dq_checks a07_fixes_and_sensitivity a08_simplify_and_recal; do
  python reports/critique_f913a36_evidence/$s.py /tmp/snap /tmp/out > /tmp/out/${s%%_*}_out.txt
done
```

- Các script chỉ dùng thư viện có trong `requirements.txt`. `a02` và `a03` nạp artifact đã commit nên cần đúng scikit-learn 1.9.1. Log gốc được tạo trên Python 3.13.12, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1.
- Phải chạy theo thứ tự: `a01` ghi toạ độ thành phố cho `a03` và `a04`; `a04` ghi dự đoán từng dòng (40 MB) cho `a05` và `a08`.
- `a04` mất khoảng 8 phút. Mỗi script còn lại mất từ vài giây đến khoảng 4 phút.
- Log của lần chạy tôi dùng là các file `*_out.txt` trong thư mục bằng chứng.

Phép kiểm tra tái lập từng byte được làm riêng, bằng chính các lệnh trong README trên một bản sao của snapshot:

```bash
cp -R /tmp/snap /tmp/rerun && cd /tmp/rerun
shasum -a 256 models/freight_rate_model.joblib validation_predictions.csv \
  data/december_chart_inputs.csv > /tmp/committed.sha256
python train.py && python predict.py
shasum -a 256 -c /tmp/committed.sha256
```

| Script | Đo cái gì | Dùng ở mục |
|---|---|---|
| `a01_data_audit.py` | Kiểm toán dữ liệu độc lập với model: thiếu, trùng, toạ độ, circuity, phân phối RPM, `quote_signal`, dịch chuyển train → validation | 2, D1, D5, D6 |
| `a02_artifact_checks.py` | Tái lập, độ nhạy thứ tự dòng, bộ dự báo index so với thực tế, biểu đồ tháng 12, phụ thuộc batch, đầu vào sai | 2, M2, M3, D3 |
| `a03_internals.py` | Hệ số tầng 1, độ đồng tuyến, đường cong lịch và vách đầu năm, tác động của `doy` trong cây, phân rã lỗi Allentown, leave-one-city-out, bao lồi, `quote_signal` theo tháng | T1, T3, T5, T6, D1, mục 8 |
| `a04_cv_experiments.py` | Temporal CV 4 fold với 10 cấu hình, 2 baseline, 7 thiết kế holdout thành phố; ghi dự đoán từng dòng | Mục 5 |
| `a05_analyze.py` | Bootstrap ghép cặp, bias theo tuần, đuôi sai số, phân khúc, sàn nhiễu, split-conformal, hiệu chuẩn Lane EB, chốt chặn envelope, bộ dự báo index theo mốc train, bảng phân vị chào giá | 1, T4, T5, G1–G5, M2 |
| `a06_dq_checks.py` | Kiểm toán bộ lọc nhãn bằng `quote_signal`, lọc theo residual, tỷ lệ lỗi dữ liệu, chi phí của index cũ, circuity | Mục 4 |
| `a07_fixes_and_sensitivity.py` | Bỏ `hav` khỏi tầng tuyến tính; độ nhạy theo `lane_shrinkage` và `ridge_alpha` | T1, T2, T4 |
| `a08_simplify_and_recal.py` | Mô hình tuyến tính đã chỉnh so với hybrid, hiệu chỉnh mức trực tuyến, ảnh hưởng ở cấp sổ giá, dải giá theo nhóm | T2, G2, G4 |

**Phương pháp chính.**

- *Khoảng tin cậy của ablation.* Bootstrap 2,000 lần, lấy mẫu lại theo ngày trong từng fold, ghép cặp theo load.
- *Sàn nhiễu.* Hiệu log-giá của hai load cùng tuyến, cùng ngày, cùng loại xe; hồi quy theo hiệu khoảng cách, tải trọng và index từng dòng; độ lệch chuẩn của phần dư chia √2.
- *Dải giá.* Split-conformal với hiệu chỉnh mẫu hữu hạn. Nhóm chuẩn và nhóm thiếu weight: hiệu chuẩn trên F1 và F2, kiểm tra trên F4. Nhóm thành phố mới: hiệu chuẩn trên ba thiết kế holdout ngẫu nhiên, kiểm tra trên bốn thiết kế còn lại.
- *Giao thức CV.* Giữ nguyên như `train.py`: dự đoán trên tập kiểm tra đã lọc theo dải RPM.

## Phụ lục B. Liên hệ với `Spotter_AI_V1_Review.md`

Bản review đó nằm ở commit sau (`c0667d4`) nên không thuộc phạm vi đánh giá. Tôi phân tích độc lập rồi mới đối chiếu.

- **Trùng kết luận, đo độc lập:** vách giá đầu năm; đầu vào sai vẫn ra giá; giá phụ thuộc batch.
- **Làm rõ thêm:** bản đó đo phụ thuộc batch trên tháng 9–10 và thấy RMSE tăng 34% ($41.46 lên $55.56); tôi đo trên artifact đã nộp cho tháng 11–12 và thấy giá lệch trung bình 0.15%. Hai kết quả nhất quán. Khác biệt đến từ sai số của bộ dự báo index ở từng mốc train: −0.127 ở mốc 31/08, +0.018 ở mốc 31/10 (bảng ở M2).
- **Mới ở tài liệu này:** `quote_signal` là bản sao của nhãn và dùng được để kiểm toán bộ lọc; ba báo giá thấp 24% cùng nguyên nhân và cách sửa; sàn nhiễu; mô hình tuyến tính chỉnh đúng bắt kịp hybrid; bias theo horizon và hiệu chỉnh mức; dải giá theo nhóm; chốt chặn envelope; chi phí của index cũ; các chỗ lệch số trong báo cáo.
- **Một điểm không đồng thuận.** Dashboard ở commit sau lấy "dải cân bằng cho Sales" là phân vị P49–P51, cho dải rộng khoảng ±0.04% (ví dụ trong bản review: $2,414.86–$2,416.75). Dải đó không phản ánh bất định của giá: dải 80% đo được là ±2.1%, tức khoảng ±$51 trên cùng load.
- **Về hướng mạng nơ-ron.** Bản review kết luận chưa đáng chuyển. Sàn nhiễu cho lý do mạnh hơn: chỉ còn 14% phương sai sai số là có thể cải thiện, với bất kỳ kiến trúc nào.
