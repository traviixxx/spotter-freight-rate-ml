# Đánh giá commit `aa90aaa`: tính khả thi của giải pháp và độ thuyết phục của RCA

**Phạm vi.** Commit `aa90aaacd991708fe52aa9f66861b913af40154d` ("update report") thêm thí nghiệm MLP trên bảng dữ liệu theo chuyến ([evaluate_tabular_mlp.py](../src/evaluate_tabular_mlp.py)), KPI dữ liệu ([ml_data_kpis.json](ml_data_kpis.json)), bảng 48,000 chuyến, artifact MLP, heatmap điểm theo ngày trên dashboard và [PDF thiết kế 14 trang](Thiet_ke_ML_du_bao_gia_cuoc.pdf). Phần "Bổ sung RCA" trong [Spotter_AI_Review_87debaa.md](Spotter_AI_Review_87debaa.md) và trang 6, 12–13 của PDF trình bày RCA.

**RCA của commit, tóm tắt.** MLP không có index ("MLP nền") đạt 89.15% theo điểm 1−WAPE trên 9,379 chuyến tháng 9–10. MLP thêm index ngày trước (D−1) đạt 97.72%. Giữ nguyên mạng có D−1 nhưng ép index về trung vị train thì MAE tăng từ $53.86 lên $107.33. Commit kết luận đây là "bằng chứng về giá trị của mức index theo ngày", và tuần 18–24/10 (điểm 88.40%) là cảnh báo cần khôi phục snapshot.

**Cách kiểm chứng.** Tôi chạy lại script của commit, rồi chạy hai bộ kiểm tra mới trên cùng dữ liệu, cùng pipeline và cùng kích thước mạng: [a10_rca_checks.py](review_aa90aaa_evidence/a10_rca_checks.py) (seed, giả thuyết cạnh tranh, thiết kế phản thực tế, bootstrap theo ngày, thời điểm cảnh báo, độ nhạy ngưỡng) và [a11_rolling_origins.py](review_aa90aaa_evidence/a11_rolling_origins.py) (lặp lại trên 4 mốc cắt). Log nằm cạnh script. Dữ liệu vẫn là dữ liệu tổng hợp của assessment.

---

## 1. Kết luận

**Hướng kết luận của RCA đúng; bằng chứng trong commit chưa chứng minh được nó.**

- **Tái lập tốt.** Chạy `python -m src.evaluate_tabular_mlp` trên bản sao sạch cho `ml_data_kpis.json` và `ml_load_table.csv.gz` trùng từng byte với bản commit, trong 8.6 giây.
- **Phép so chính bị gây nhiễu.** MLP nền sai vì biến xu hướng `day_number` ngoại suy tuyến tính, không chỉ vì thiếu index. Bỏ riêng `day_number` (vẫn không có index) đưa điểm từ 89.15% lên 97.51%, chỉ kém bản D−1 0.21 điểm.
- **Phép ép trung vị nằm ngoài miền dữ liệu.** Trung vị train là 1.142, cao hơn mọi giá trị index của kỳ test (0.767–1.068). Con số $53.47 đo phản ứng của mạng khi ngoại suy, không đo "giá trị của index theo ngày". Phần thật sự đến từ biến thiên theo ngày chỉ là **$5.88/chuyến** [95% CI 3.41–8.61]; phần còn lại là mức index.
- **74% khoảng cách $202 đến từ việc huấn luyện lại**, không phải từ giá trị index đưa vào lúc dự báo.
- **"Sự cố" tuần 18–24/10 không phải suy giảm.** MLP nền dưới 95% ở cả 61/61 ngày test và chỉ đạt 93.22% ngay trên validation. Quy tắc cảnh báo của chính commit đã bật từ 14/09.
- **Khi lặp lại trên 4 mốc cắt, kết luận "index có giá trị" đứng vững**: bản D−1 giữ 97.15–98.02% ở cả 4 mốc, còn bản không index không trend dao động 94.30–98.15%. Đây là bằng chứng commit cần nhưng chưa có.
- **Về tính khả thi.** Gate dữ liệu và snapshot D−1 khả thi. MLP không khả thi làm model chính (thua hybrid kể cả khi được hiệu chuẩn như hybrid). Ngưỡng cảnh báo 95% chỉ bật khi giá lệch hệ thống khoảng +3.6% hoặc quá −6%, tương đương $0.8–1.3 triệu trên sổ giá test $22.1 triệu.
- **Quyết định giữ hybrid làm chuẩn vẫn đúng.**

---

## 2. Khung đánh giá và nguồn

Tôi dùng các nguyên tắc dưới đây làm tiêu chí. Mỗi dòng ghi nguồn và phép kiểm tra đã áp dụng cho commit.

| Nguyên tắc | Nguồn | Áp dụng cho commit |
|---|---|---|
| Đánh giá dự báo trên nhiều mốc cắt (rolling origin), không dựa vào một cửa sổ | Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*; Hewamalage et al. 2023, *Forecast evaluation for data scientists* | Lặp lại phép so trên 4 mốc cắt (mục 4, tiêu chí 5) |
| Hoán vị hoặc thay giá trị một feature đẩy model ra vùng không có dữ liệu; cần đo bằng model khác hoặc phản thực tế trong miền | Hooker, Mentch & Zhou 2021, *Unrestricted permutation forces extrapolation*; Molnar et al. 2020 về giới hạn của permutation importance | Kiểm tra phép ép trung vị; thay bằng 4 phản thực tế trong miền (tiêu chí 4) |
| MLP ReLU ngoại suy gần tuyến tính ra ngoài miền train | Xu et al. 2021, *How Neural Networks Extrapolate* (ICLR) | Giải thích vì sao `day_number` 243–303 (train chỉ 0–180) làm lệch giá |
| Phương sai do seed và lấy mẫu dữ liệu phải được báo cáo khi so model | Bouthillier et al. 2021, *Accounting for Variance in ML Benchmarks* (MLSys) | 11 seed; bootstrap theo ngày (tiêu chí 6) |
| So độ chính xác hai dự báo trên cùng mẫu cần kiểm định có tính tự tương quan | Diebold–Mariano, hiệu chỉnh Harvey–Leybourne–Newbold (có trong `statsmodels`) | Dùng bootstrap ghép cặp theo khối ngày thay thế, cùng mục đích |
| RCA phải liệt kê mọi nguyên nhân đóng góp và hành động cho từng nguyên nhân | Google SRE Book, ch. 15 *Postmortem Culture*; SRE Workbook, ch. 10 | Tiêu chí 1, 2, 7 |
| Tương quan khác nhân quả; cảnh giác biến gây nhiễu; luôn có baseline đơn giản và khoảng bất định | Skill `statistical-analysis` của Anthropic (`anthropics/knowledge-work-plugins`) | Tiêu chí 2, 3, 6 |
| Phát hiện dịch chuyển nhỏ của trung bình bằng CUSUM/EWMA thay vì ngưỡng cố định | NIST/SEMATECH *e-Handbook of Statistical Methods*, mục CUSUM | Đánh giá ngưỡng 95% (mục 5) |

**Nguồn kỹ năng (skill) có thể cài cho Claude Code** nếu muốn áp dụng lặp lại khung này. Tôi mới đọc bản của Anthropic; các bản cộng đồng cần đọc `SKILL.md` và script trước khi cài.

- `anthropics/knowledge-work-plugins` → `data/skills/statistical-analysis`: thống kê mô tả, xu hướng, ngoại lai, kiểm định, các bẫy (nhân quả, so sánh bội, Simpson).
- `K-Dense-AI/scientific-agent-skills` → `statistical-analysis`: chọn kiểm định, kiểm tra giả định, effect size, power, phương án Bayes.
- `davila7/claude-code-templates` → `statistical-analysis`; `lingzhi227/claude-skills` → `data-analysis`.

---

## 3. Tái lập

| Hạng mục | Kết quả |
|---|---|
| `python -m src.evaluate_tabular_mlp` trên `git archive aa90aaa` | `ml_data_kpis.json` và `ml_load_table.csv.gz` trùng từng byte; 8.6 giây |
| Hàm fit có seed (a10) với seed 42 | Trùng commit: 89.15% / $256.09 và 97.72% / $53.86 |
| KPI gate | Train, validation, test đều qua mọi ngưỡng (đầu vào 100%, nhãn 98.5–98.6%, D−1 99.5–100%) |

---

## 4. RCA được chấm theo 7 tiêu chí

| # | Tiêu chí | Đánh giá | Bằng chứng ngắn |
|---|---|---|---|
| 1 | Triệu chứng và dòng thời gian | **Không đạt** | Sai số có từ ngày đầu, không có thời điểm suy giảm |
| 2 | Xét nguyên nhân cạnh tranh | **Không đạt** | Bỏ `day_number` cho 97.51% mà không cần index |
| 3 | Đối chứng thay một yếu tố mỗi lần | **Một phần** | Hai arm khác nhau ở index *và* ở việc trend còn bị gây nhiễu hay không |
| 4 | Phản thực tế nằm trong miền dữ liệu | **Không đạt** | Trung vị train 1.142 cao hơn mọi giá trị test |
| 5 | Lặp lại trên nhiều cửa sổ | **Thiếu** | Chỉ một cửa sổ; tôi bổ sung 4 mốc cắt |
| 6 | Bất định (seed, lấy mẫu) | **Thiếu** | Một seed; dấu của bias đổi theo seed |
| 7 | Hành động khắc phục so với phương án khác | **Một phần** | Hiệu chỉnh mức bằng nhãn cho kết quả tương đương khôi phục snapshot |

Commit có hai điểm đáng ghi nhận: PDF tự nói rõ phép so hai mạng "còn gồm tác động của việc học lại trọng số" và "chưa xác lập tác động nhân quả". Phần tóm tắt trong review md thì bỏ hai lưu ý này.

### Tiêu chí 1. Không có sự cố để truy nguyên

| Kỳ | Điểm theo ngày của MLP nền | Số ngày >95% |
|---|---|---:|
| Validation (07–08), dùng để chọn kích thước mạng | 89.32%–97.39%, gộp 93.22% | 24/62 |
| Test (09–10) | 85.95%–90.25% | 0/61 |

Quy tắc "hai cửa sổ 7 ngày liền nhau ≤95%, mỗi cửa sổ ≥200 nhãn" bật ngay ngày **14/09** (89.63%, 89.75%). Tuần 18–24/10 (88.40%) giống mọi tuần khác. Đây là một model chưa bao giờ đạt chuẩn, được dựng làm đối chứng, không phải một sự cố vận hành. RCA vì vậy đang tìm nguyên nhân cho một lỗi do chính thiết kế thí nghiệm tạo ra.

### Tiêu chí 2. Nguyên nhân cạnh tranh: xu hướng ngoại suy

MAE của MLP nền ($256.09) bằng bias (+$256.09): sai số gần như hoàn toàn là một mức lệch chung. PDF nhận ra điều này nhưng chỉ xét một nguyên nhân (thiếu index). Phép thử dưới đây xét thêm nguyên nhân thứ hai.

| Biến thể (seed 42; trung bình 5 seed trong ngoặc) | Điểm | MAE | Bias | Lệch ≤5% |
|---|---:|---:|---:|---:|
| Nền, như commit | 89.15% (88.36%) | $256.09 | +$256.09 | 1.28% |
| **Nền bỏ `day_number`, vẫn không index** | **97.51% (97.45%)** | $58.86 | −$3.07 | 90.64% |
| D−1, như commit | 97.72% (97.68%) | $53.86 | +$28.74 | 92.56% |
| D−1 bỏ `day_number` | 94.91% (94.77%) | $120.12 | −$119.95 | 49.04% |
| Index cùng ngày thay cho D−1 | 98.10% (97.90%) | $44.92 | −$6.01 | 94.94% |

Cơ chế: train (01–06) có index tăng mạnh vào tháng 4–6, nên khi thiếu index, mạng gán mức tăng đó cho `day_number`. Test có `day_number` 243–303, ngoài miền train 0–180, và MLP ReLU ngoại suy gần tuyến tính theo hướng đó (Xu et al. 2021). Kết quả là giá cao hơn thực tế khoảng 10.6%. Đây là sai lệch do biến bị bỏ sót: index là biến gây nhiễu của hệ số xu hướng.

Cấu trúc giá theo từng chuyến của MLP nền không kém: sau khi bỏ mức lệch chung, độ lệch chuẩn sai số log là 2.27%, thấp hơn bản D−1 (2.66%), và điểm đạt 98.25% so với 97.93%. Lỗi nằm hoàn toàn ở mức giá.

Kết quả "bỏ trend vẫn 97.51%" là trùng hợp của cửa sổ 09–10: index giảm (−0.208) và xu hướng tăng triệt tiêu nhau. Vì vậy cần tiêu chí 5.

### Tiêu chí 3–4. Thiết kế phản thực tế

Giữ nguyên trọng số của mạng D−1, chỉ thay giá trị index đưa vào:

| Index đưa vào (test có index 0.767–1.068, trung bình 0.924) | Trung bình | Điểm | MAE |
|---|---:|---:|---:|
| D−1 thực tế (như commit) | 0.924 | 97.72% | $53.86 |
| Trung vị train (như commit), **ngoài miền test** | 1.142 | 95.45% | $107.33 |
| Hằng số bằng trung bình kỳ test: đúng mức, bỏ biến thiên ngày | 0.924 | 97.47% | $59.74 |
| Trung bình 7 ngày trượt đến D−1 | 0.924 | 97.50% | $58.93 |
| Trung bình 28 ngày trước mốc cắt (biết được tại 31/08) | 0.978 | 97.14% | $67.44 |
| Hoán vị trong kỳ test (5 lần) | 0.924 | 97.32% | $63.23 |

Phân rã khoảng cách $202.23 giữa hai mạng:

| Thành phần | USD/chuyến | Tỷ trọng |
|---|---:|---:|
| Huấn luyện lại có index (index vẫn ép ở trung vị) | 148.76 | 74% |
| Đưa đúng giá trị D−1 vào cùng trọng số | 53.47 | 26% |
| … trong đó: đúng **mức** index | 47.59 | |
| … trong đó: **biến thiên theo ngày** | 5.88 [3.41, 8.61] | |

Câu "bằng chứng về giá trị của mức index theo ngày" vì vậy nên viết lại. Phần lớn giá trị nằm ở việc có index trong lúc train để tách nó khỏi xu hướng, và ở việc biết đúng mức thị trường. Biến thiên theo ngày đóng góp khoảng $6/chuyến (0.25 điểm).

### Tiêu chí 5. Lặp lại trên 4 mốc cắt

Cùng pipeline; train đến mốc T, chấm tháng T+3 đến T+4 (giống khoảng cách của commit); trung bình 3 seed.

| Train đến | Chấm | Index test − train | Nền | Nền bỏ trend | D−1 | D−1 bỏ trend |
|---|---|---:|---:|---:|---:|---:|
| 31/03 | 06–07 | +0.243 | 97.40% | 94.30% | 97.15% | 97.70% |
| 30/04 | 07–08 | +0.049 | 89.46% | 96.30% | 97.46% | 97.36% |
| 31/05 | 08–09 | −0.160 | 88.28% | 98.15% | 98.02% | 96.11% |
| 30/06 | 09–10 | −0.208 | 88.74% | 97.46% | 97.90% | 94.83% |

- Bản D−1 là bản duy nhất ổn định ở cả 4 mốc (97.15–98.02%).
- Bản bỏ trend không index rớt xuống 94.30% (bias −5.7%) khi thị trường tăng sau mốc cắt.
- Bản nền chỉ đúng ở mốc đầu và lệch +10.5% đến +11.7% ở 3 mốc sau.

Đây là bằng chứng thuyết phục cho vai trò của index: không phải vì thắng một đối thủ yếu trong một cửa sổ, mà vì giữ được chất lượng khi thị trường đi theo cả hai chiều.

### Tiêu chí 6. Bất định

| Đại lượng | Một seed (commit) | 11 seed | Bootstrap 61 ngày, 95% CI |
|---|---|---|---|
| Điểm MLP nền | 89.15% | 87.06%–89.15% (TB 88.42%) | |
| Điểm MLP D−1 | 97.72% | 96.86%–98.19% (TB 97.80%) | [97.66%, 97.77%] |
| Khoảng cách D−1 − nền | 8.57 điểm | 8.57–10.96 | [8.36, 8.77] |
| Bias MLP D−1 | +$28.74 | **−$65.09 đến +$34.62** (6 âm, 5 dương) | |
| Lệch ≤5% của MLP D−1 | 92.56% | | [91.96%, 93.10%] |

Khoảng cách giữa hai arm chắc chắn về mặt thống kê, nhưng điều đó không cứu được thiết kế bị gây nhiễu ở tiêu chí 2. Nhận định của PDF rằng MLP D−1 "báo cao" (+$28.74) không vững: dấu của bias đổi theo seed. Seed 42 lại là seed cho MLP nền tốt nhất trong 11 seed.

### Tiêu chí 7. Hành động khắc phục chưa được so với phương án khác

| Phương án cho MLP nền (không index) | Điểm | MAE |
|---|---:|---:|
| Không làm gì | 89.15% | $256.09 |
| Hiệu chuẩn mức theo loại xe từ nhãn 07–08 (cách A09 làm cho hybrid) | 96.28% | $87.73 |
| Hiệu chỉnh mức trực tuyến: nhân với sai số log trung bình 7 ngày gần nhất | **98.28%** | **$40.62** |
| So sánh: thêm D−1 (như commit) | 97.72% | $53.86 |

Hiệu chỉnh mức từ nhãn quay về cho kết quả ngang hybrid D−1 (98.48%) mà không cần index. RCA kết luận "hành động phù hợp là khôi phục snapshot" mà chưa so với phương án này. Hai phương án bổ sung nhau: snapshot giúp từ ngày đầu, nhãn quay về sửa phần lệch mà index không giải thích.

### RCA được viết lại theo số liệu

> **Triệu chứng.** MLP không có index báo cao khoảng 10.6% trên mọi chuyến từ ngày đầu kỳ test; đã thấp hơn 95% ngay trên validation.
>
> **Nguyên nhân gốc.** Hệ số của xu hướng `day_number` bị lệch vì thiếu biến thị trường trong giai đoạn index tăng (01–06). MLP ReLU ngoại suy xu hướng này ra ngoài miền train.
>
> **Yếu tố đóng góp.** (a) Không có vòng hiệu chỉnh mức từ nhãn; (b) arm không đạt chuẩn trên validation vẫn được dùng làm đối chứng; (c) chỉ đánh giá một cửa sổ.
>
> **Bằng chứng.** Bỏ `day_number` loại gần hết bias trong cửa sổ 09–10; thêm index giữ chất lượng ổn định qua 4 mốc cắt; hiệu chỉnh mức 7 ngày cũng loại được lỗi.
>
> **Hành động.** Giữ index trong train và lúc phục vụ; thêm hiệu chỉnh mức từ nhãn; đánh giá mọi biến thể trên nhiều mốc cắt.

---

## 5. Tính khả thi của từng thành phần

| Thành phần | Đánh giá | Lý do |
|---|---|---|
| Gate và KPI dữ liệu trước khi fit | **Khả thi** | Đơn giản, tái lập được, dừng trước fit khi KPI dưới ngưỡng. Hạn chế: chưa bao giờ được thử với dữ liệu xấu, nên không biết ngưỡng 95–99% có bắt được sự cố thật không; index 9 và toạ độ (0,0) vẫn lọt |
| Snapshot index D−1 | **Khả thi, có giá trị** | Ổn định qua 4 mốc cắt. Chi phí so với index cùng ngày: 0.38 điểm (97.72% so với 98.10%). Còn phụ thuộc giả định index được công bố trước giờ báo giá |
| MLP làm model chính | **Không khả thi** | 97.72% so với 98.48% của hybrid D−1; vẫn thua khi được hiệu chuẩn như hybrid (97.90%). 7.44% chuyến lệch >5%, trong khi nhiễu không thể giảm (σ ≈ 1.45%) chỉ cho 0.08%. Bias không ổn định theo seed |
| MLP chạy ngầm làm challenger | **Khả thi** | Chi phí thấp (vài giây). Cần báo cáo nhiều seed và nhiều mốc cắt trước khi so |
| Cảnh báo "hai tuần ≤95%" | **Khả thi về kỹ thuật, yếu về thống kê** | Xem dưới |
| Heatmap điểm theo ngày | **Khả thi** | Hữu ích để nhìn, nhưng điểm 1−WAPE theo ngày dao động ít (97.5–97.9% theo tuần với MLP D−1), khó thấy dịch chuyển nhỏ |

**Độ nhạy của ngưỡng 95%.** Dịch toàn bộ giá của MLP D−1 một tỷ lệ cố định trên kỳ test:

| Lệch hệ thống | Điểm | Giá trị lệch trên sổ giá test |
|---:|---:|---:|
| +1% / −1% | 97.20% / 97.96% | $221K |
| +3% / −3% | 95.61% / 97.49% | $664K |
| +4% / −4% | **94.68%** / 96.84% | $885K |
| +6% / −6% | 92.70% / **95.09%** | $1.33M |

Ngưỡng chỉ bật khi giá cao hơn khoảng 3.6% hoặc thấp hơn quá 6%. Nó lệch về một phía: báo thấp phải nặng gần gấp đôi mới bị phát hiện. Với cách đo hiện tại, một lỗi lệch 3% kéo dài vẫn không gây cảnh báo. Theo dõi trực tiếp bias có dấu bằng CUSUM hoặc EWMA (NIST e-Handbook) phát hiện được dịch chuyển nhỏ cỡ 1σ.

---

## 6. Đề xuất

| Ưu tiên | Việc | Tiêu chí hoàn tất |
|---|---|---|
| **P0** | Sửa câu kết luận RCA trong review md: thay "bằng chứng về giá trị của mức index theo ngày" bằng phân rã mức / biến thiên / huấn luyện lại | Con số $5.88 (biến thiên ngày) và 74% (huấn luyện lại) xuất hiện trong tài liệu |
| **P0** | Thay phép ép trung vị train bằng phản thực tế trong miền (trung bình kỳ, trung bình trượt, giá trị cuối trước mốc cắt) | Mọi giá trị phản thực tế nằm trong khoảng index của kỳ test |
| **P0** | Thêm arm "nền bỏ `day_number`" vào bảng đối chứng | Bảng có ít nhất hai giả thuyết cho bias +$256 |
| **P1** | Đánh giá trên nhiều mốc cắt và nhiều seed; báo cáo khoảng | Bảng 4 mốc × ≥5 seed; không nêu dấu bias khi nó đổi theo seed |
| **P1** | Đưa hiệu chỉnh mức từ nhãn vào danh sách hành động khắc phục | So snapshot, hiệu chỉnh mức và cả hai trên cùng kỳ |
| **P1** | Bổ sung cảnh báo theo bias có dấu (CUSUM/EWMA) cạnh ngưỡng 95% | Lệch 1% kéo dài bị phát hiện trong ≤7 ngày trên backtest |
| **P2** | Không dùng arm đã dưới ngưỡng trên validation làm "sự cố" minh hoạ | Ví dụ cảnh báo trên dashboard dùng một sự cố tái hiện được, ví dụ mất nguồn index |

---

## 7. Nguồn tham khảo

- Hyndman, R. J. & Athanasopoulos, G. *Forecasting: Principles and Practice*, 3rd ed. Tóm tắt về đánh giá dự báo và time-series cross-validation: [SAS blog (Hyndman về độ chính xác)](https://blogs.sas.com/content/forecasting/2016/03/18/rob-hyndman-measuring-forecast-accuracy), [SAS blog (Hyndman về time-series CV)](https://blogs.sas.com/content/forecasting/2016/06/09/rob-hyndman-on-time-series-cross-validation)
- Hewamalage, H., Ackermann, K. & Bergmeir, C. (2023). *Forecast evaluation for data scientists: common pitfalls and best practices*. [Springer DMKD](https://link.springer.com/article/10.1007/s10618-022-00894-5) · [arXiv](https://arxiv.org/pdf/2203.10716v1)
- Hooker, G., Mentch, L. & Zhou, S. (2021). *Unrestricted permutation forces extrapolation*. Statistics and Computing 31:82. [Springer](https://link.springer.com/article/10.1007/s11222-021-10057-z) · [arXiv](https://arxiv.org/abs/1905.03151)
- Molnar, C. et al. (2020). *General pitfalls of model-agnostic interpretation methods*. [arXiv](https://arxiv.org/abs/2007.04131v1)
- Xu, K. et al. (2021). *How Neural Networks Extrapolate: From Feedforward to Graph Neural Networks*. ICLR. [arXiv](https://arxiv.org/abs/2009.11848v3)
- Bouthillier, X. et al. (2021). *Accounting for Variance in Machine Learning Benchmarks*. MLSys. [Proceedings](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html) · [arXiv](https://arxiv.org/abs/2103.03098)
- Diebold–Mariano với hiệu chỉnh Harvey–Leybourne–Newbold: [statsmodels `diebold_mariano_test`](https://www.statsmodels.org/dev/generated/statsmodels.tsa.stattools.diebold_mariano_test.html)
- Google SRE Book, ch. 15 *Postmortem Culture*: [sre.google](https://sre.google/sre-book/postmortem-culture/) · SRE Workbook, ch. 10: [sre.google](https://sre.google/workbook/postmortem-culture/)
- NIST/SEMATECH *e-Handbook of Statistical Methods*, CUSUM: [itl.nist.gov](https://itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm)
- Skill `statistical-analysis` của Anthropic: [GitHub `anthropics/knowledge-work-plugins`](https://github.com/anthropics/knowledge-work-plugins/blob/main/data/skills/statistical-analysis/SKILL.md) · danh mục: [skills.sh](https://www.skills.sh/anthropics/knowledge-work-plugins/statistical-analysis)
- Skill cộng đồng (chưa kiểm tra nội dung): [K-Dense statistical-analysis](https://claudeskills.info/skills/k-dense-ai/scientific-agent-skills/statistical-analysis/) · [davila7 statistical-analysis](https://claudemarketplaces.com/skills/davila7/claude-code-templates/statistical-analysis) · [lingzhi227 data-analysis](https://skills.sh/lingzhi227/claude-skills/data-analysis)

## Phụ lục. Cách chạy lại

```bash
mkdir -p /tmp/aa90 && git archive aa90aaacd991708fe52aa9f66861b913af40154d | tar -x -C /tmp/aa90
(cd /tmp/aa90 && python -m src.evaluate_tabular_mlp)          # tái lập số của commit, ~9 s
python -I reports/review_aa90aaa_evidence/a10_rca_checks.py /tmp/aa90      # ~75 s
python -I reports/review_aa90aaa_evidence/a11_rolling_origins.py /tmp/aa90 # ~60 s
```

Chạy trong `.venv` của repo (Python 3.13, scikit-learn 1.9.1, threadpoolctl 3.8). Bootstrap dùng 2,000 lần lấy mẫu lại 61 ngày test, ghép cặp theo chuyến; khoảng tin cậy không gồm phương sai do seed. Mức nhiễu σ ≈ 1.45% lấy từ phép đo cặp chuyến cùng tuyến, cùng ngày trong [bản phản biện f913a36](Spotter_AI_Critique_f913a36.md).
