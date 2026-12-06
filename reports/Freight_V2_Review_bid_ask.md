# Đánh giá bản V2 trên nhánh `v2/bid-ask-forecast`

**Đối tượng.** Nhánh `v2/bid-ask-forecast` trỏ cùng commit `15c385e` với `baseline-f913a36`. Toàn bộ phần V2 nằm trong cây làm việc, chưa commit: 11 file sửa, 1 file xoá, 34 file mới chưa track (trong đó 17 file là bằng chứng của bản review `15c385e`). Bản được review có dấu vân tay `658ff5c4289eeb3c` (SHA-256 trên 153 file, xem `v07`). Ngày đánh giá: 06/12/2026.

**V2 gồm gì.** Ba phần đã có code, một phần chưa có:

| Phần | File chính | Trạng thái |
|---|---|---|
| Giá tham chiếu P49/P50/P51 theo tuyến có hướng × loại xe | `src/historical_prices.py`, `src/generate_sales_reference.py` | Có code và test |
| Cổng quyết định margin ("Quality") từ báo cáo thị trường của Sales | `src/market_quality.py`, `src/quote_decisions.py`, `predict.py --sales-market` | Có code và test |
| Bàn Sales: NET, lãi, tải tối đa, phản giá, tổng hợp ngày/tuần | `reports/sales_economics.js`, `reports/sales_negotiation.js`, dashboard | Có code và test |
| Model dự báo bid/ask 1–30 ngày | — | **Chưa có.** `V2.md` ghi rõ đang chờ dữ liệu |

**Cách kiểm chứng.** Xuất cây làm việc ra bản sao sạch, dựng môi trường chỉ từ `requirements.lock`, chạy mọi lệnh. Sau đó chạy bảy bộ kiểm tra mới, script và log nằm trong [review_v2_evidence/](review_v2_evidence/). Khoảng tin cậy là bootstrap ghép cặp theo ngày, một trọng số cho mỗi ngày ở mọi fold chứa ngày đó.

**Giới hạn.** Dữ liệu chỉ có `posted_rate`; không có bid, ask, giá chốt, chi phí hay kết quả thắng/thua. Mọi phép đo độ chính xác vì vậy là trên giá đăng của tháng 1–10/2025. Tôi không mở dashboard bằng trình duyệt; logic bàn Sales được chạy với DOM giả (`v06`). Máy không có Node, nên test `.cjs` chạy bằng JavaScriptCore.

---

## 1. Kết luận

**Source chạy ổn và tái lập được. Phần toán của V2 đúng. Vấn đề nằm ở lựa chọn thiết kế: bàn Sales neo giá vào một mốc kém chính xác hơn model sẵn có khoảng 3,5 lần, và cổng margin tin hoàn toàn vào số do Sales tự khai.**

- **Source chạy ổn.** Trên bản sao sạch: train lại, predict (có và không có `--sales-market`), score, 14 test Python, test JS và 5 script sinh dữ liệu đều chạy xong. Dự báo, bảng quyết định và dữ liệu dashboard trùng từng byte với cây làm việc.
- **V2 chưa dự báo bid/ask.** Không có dòng code hay dữ liệu nào cho việc đó, và tài liệu nói đúng như vậy. Tên nhánh mô tả mục tiêu, chưa phải nội dung.
- **Mốc giá P50 kém model rõ rệt.** Trên cùng 33.698 chuyến ngoài mẫu: P50 có MAPE 4,50%, model 1,29%. Tỷ lệ chuyến lệch không quá 5% là 62,5% so với 99,6%. MAE chênh $76,50/chuyến [74,35; 78,67].
- **P50 thiếu độ phủ.** 15,6% chuyến tháng 11–12 không có mốc (1.867/12.000), gồm toàn bộ 1.447 chuyến qua thành phố mới. Model định giá được cả 12.000.
- **P50 lệch thấp có hệ thống.** Trên 10.133 chuyến validation có mốc, tổng P50 thấp hơn tổng dự báo của model $590.532 (−2,41%); riêng tháng 12 là −3,63%. Nguyên nhân: P50 gộp 10 tháng, bỏ qua xu hướng tăng và phụ phí cuối quý.
- **Dải "P49–P51" không phải dải bất định.** Bề rộng trung vị 0,13% của P50; giá thật rơi vào dải này 0,99% số lần. Muốn chứa 90% giá thật quanh P50 cần ±8,2%.
- **Cổng margin tính đúng nhưng không độc lập.** 20.000 ca fuzz khớp công thức. Tuy nhiên biên tối thiểu, half-life và phân phối chi phí đều nằm trong file do Sales cung cấp, và cổng không so giá chào với dự báo của model.
- **Hai trong năm lỗi P1 của bản review `15c385e` đã sửa** (thay artifact, thay file train). Ba lỗi còn mở.
- **Dự báo trước 30 ngày khả thi ở mức 2–3,4% MAPE** cho giá đăng khi chưa biết index tương lai, nhưng bias đổi dấu theo kỳ (−2,4% đến +5,8%). Với bid/ask thì chưa có dữ liệu để nói gì.

**Khuyến nghị chính:** đổi mốc của bàn Sales sang dự báo của model kèm dải 90% đã hiệu chuẩn; giữ P50 lịch sử làm thông tin đối chiếu, có ghi số mẫu.

---

## 2. Source có chạy ổn không

| Lệnh | Kết quả |
|---|---|
| `python -m unittest discover -s tests` | 7 test OK |
| `python tests/test_invariants.py` | 7/7 PASS |
| `python predict.py` | Trùng từng byte: dự báo, file tháng 12, bảng quyết định, summary |
| `python predict.py --sales-market examples/sales_market.json` | Chạy xong; `predicted_rate` không đổi; 12.000 dòng `REVIEW` |
| `python train.py --validate` | Chạy xong (66 giây); 749/751 metric trùng, chỉ khác thời gian fit và hash artifact |
| `predict.py` sau khi train lại | Dự báo và bảng quyết định trùng từng byte |
| `python score.py …` | Hợp lệ 12.000 + 31 dòng |
| `generate_sales_reference`, `evaluate_tabular_mlp`, `generate_pricing_dashboard`, `generate_report`, `build_model_explainer.py` | Đều chạy xong; `sales_reference.js` và `pricing_dashboard_data.js` trùng từng byte |
| `tests/test_sales_net.cjs` (qua JavaScriptCore) | Mọi assertion qua |
| 200.000 ca ngẫu nhiên cho `loadEconomics` | 0 vi phạm: giá sàn là ask nhỏ nhất đạt biên, tải tối đa là tải lớn nhất đạt biên, ask hoà vốn cho lãi 0 |
| Logic bàn Sales với DOM giả | Chọn kỳ, chọn chuyến, kịch bản minh hoạ, đổi ask, ghi vào kỳ, chuyến không có mốc: đều chạy |

Hai điểm cần bổ sung để người khác chạy lại được:

- README chỉ hướng dẫn `tests/test_invariants.py`. Bảy unit test mới và test `.cjs` chưa được nhắc tới, và test `.cjs` cần Node, thứ chưa được ghi trong yêu cầu môi trường.
- Phần refactor chốt chặn (`PriceEnvelope`) cho kết quả giống hệt hàm cũ trên 12.000 dự báo, trên giá bị nhiễu, trên giá có NaN và trên tập con có index không liên tục (`v02`, mục 1).

---

## 3. Mốc giá P50 cho Sales: phát hiện chính

Bàn Sales lấy P50 của `posted_rate` (USD/chuyến) trên các chuyến cùng điểm đi, điểm đến và loại xe từ 01/01 đến 31/10/2025, và đặt ask mặc định bằng P50. Dự báo của model không xuất hiện trên bàn Sales.

Tôi đo P50 đúng như V2 định nghĩa, trên 4 fold ngoài mẫu của `train.py`: lịch sử đến mốc cắt dựng bảng giá, hai tháng kế tiếp được chấm. Model được fit trên cùng lịch sử và chấm trên cùng dòng.

| Fold | Độ phủ P50 | MAPE P50 | MAPE model | Lệch ≤5%: P50 | Lệch ≤5%: model | Bias P50 |
|---|---:|---:|---:|---:|---:|---:|
| F1 (train 4 tháng) | 81,7% | 6,22% | 1,50% | 41,9% | 99,0% | −5,78% |
| F2 | 89,5% | 4,17% | 1,22% | 66,1% | 99,9% | −0,73% |
| F3 | 91,9% | 3,91% | 1,22% | 69,8% | 99,8% | +0,38% |
| F4 | 93,8% | 3,84% | 1,22% | 70,5% | 99,8% | −0,79% |
| **Gộp** | **89,2%** | **4,50%** | **1,29%** | **62,5%** | **99,6%** | **−1,66%** |

Số liệu model lấy trên đúng các chuyến có mốc P50. Chênh lệch gộp: MAE +$76,50 [74,35; 78,67], score −3,23 điểm [−3,32; −3,15].

### Vì sao P50 lỏng

- **Gộp 10 tháng.** Giá có xu hướng tăng trong năm, biến động theo `market_index` và tăng cuối quý. Trung vị cả kỳ bỏ qua cả ba. Chuẩn hoá theo quãng đường (trung vị RPM × quãng đường của chuyến) chỉ cải thiện từ 4,50% xuống 4,16%.
- **Nhóm rất mỏng.** Trung vị 3 chuyến mỗi nhóm trên cả 10 tháng. Ở validation, 20,0% chuyến có mốc dựa trên dưới 3 chuyến, 9,3% dựa trên đúng 1 chuyến.
- **Trong cùng một nhóm, giá vốn đã phân tán.** Với nhóm có từ 5 chuyến, khoảng dao động trung vị của giá là 12,5%.

Độ chính xác theo số chuyến đứng sau mốc:

| Số chuyến lịch sử | Tỷ trọng chuyến | MAPE P50 | MAPE model | Giá thật nằm trong P49–P51 |
|---|---:|---:|---:|---:|
| 0 (không có mốc) | 10,8% | — | 1,37% | — |
| 1 | 15,7% | 5,66% | 1,37% | 0,02% |
| 2 | 15,5% | 4,69% | 1,31% | 0,77% |
| 3–5 | 31,9% | 4,46% | 1,28% | 1,38% |
| 6–10 | 20,7% | 3,80% | 1,24% | 1,73% |
| >10 | 5,4% | 3,40% | 1,19% | 1,57% |

Ngay cả nhóm dày nhất (>10 chuyến), P50 vẫn lệch gấp gần 3 lần model.

### Hệ quả cho tháng 11–12

Trên 10.133 chuyến validation có mốc (chưa có nhãn, nên so với chính dự báo của model):

- P50 nằm **ngoài dải 90% của model ở 63,6% chuyến**.
- P50 thấp hơn model trên 5% ở 28,0% chuyến; cao hơn trên 5% ở 5,8%.
- Tổng P50 là $23.882.603, tổng dự báo model là $24.473.135: thấp hơn $590.532.
- Ví dụ ngay ở chuyến mặc định của dashboard (`TE-000001`, Baton Rouge → Mobile, Flatbed): model báo $855,16 với dải 90% là $834,61–$876,22; P50 là $946,26 từ 5 chuyến.

Backtest cho thấy bên nào đáng tin hơn: trên 33.698 chuyến có nhãn, tổng P50 lệch −$1.319.292 (−1,66%) so với giá thật, model lệch −$176.202 (−0,22%). 7,7% chuyến có P50 lệch trên 10%; với model là 0,10%.

### Đề xuất

1. Mốc mặc định của bàn Sales là `predicted_rate`; dải hiển thị là `band_lo_90`–`band_hi_90` (đã có sẵn trong bảng quyết định).
2. Giữ P50 lịch sử như thông tin đối chiếu, kèm số chuyến và khoảng thời gian; ẩn hoặc gắn cờ khi dưới 3 chuyến.
3. Đổi tên "P49–P51" thành "biên duyệt quanh trung vị", hoặc bỏ. Không hiển thị nó ở vị trí người dùng sẽ đọc như độ bất định.
4. Thêm một dòng "Model" vào bảng kịch bản để NET, lãi và tải tối đa được tính cả ở giá model.

---

## 4. Cổng margin "Quality"

### Phần đúng

- **Công thức khớp tài liệu.** `q = (1 + Σw·z)/(2 + Σw)` với `w = 2^(−tuổi/H)`; Quality là xác suất chi phí hỗn hợp không vượt `(1−m)·p`; giá sàn là phân vị 95% của chi phí chia `(1−m)`, làm tròn lên cent.
- **Fuzz 20.000 ca** so với một bản tính độc lập bằng phân số chính xác: 2 ca lệch, đều ở biên 95% khi trọng số bằng chứng nhỏ cỡ 10⁻³⁰. Quality không giảm khi giá tăng; Quality tại giá sàn luôn ≥95.
- **720 tổ hợp "tự nhiên"** (95/5, 90/10, 97/3 với q từ 1–12 ca): quyết định luôn nhất quán với `floor_usd`.
- **Xử lý thiếu dữ liệu đúng hướng:** thiếu báo cáo, báo cáo hết hạn, chưa có ca kiểm chứng, thiếu phân phối chi phí đều cho `REVIEW` với mã lý do, Quality để trống. Kết quả biết sau thời điểm báo giá bị loại.

### Phần cần sửa

| Ưu tiên | Phát hiện | Bằng chứng (`v02`, `v03c`) | Đề xuất |
|---|---|---|---|
| P1 | Tham số chính sách nằm trong file do Sales cung cấp | Đặt `min_margin=0` rồi chào $1.050: `MARGIN_PASS`. Khai cả hai kịch bản chi phí bằng $500 rồi chào $700: `MARGIN_PASS` | Biên tối thiểu, ngưỡng 95%, half-life và prior thuộc về file policy có phiên bản; phân phối chi phí cần nguồn đối chiếu |
| P1 | Cổng không so giá chào với dự báo của model | Giá $700 thấp hơn dự báo $855,16 tới 18%, ngoài dải 90% của model, vẫn `quote_envelope_flag=OK` | Thêm điều kiện: giá chào ngoài dải 90% của model thì chuyển duyệt |
| P1 | Half-life là tham số của từng báo cáo | Cùng bằng chứng: H=1 ngày cho q=0,50; H=30 cho 0,40; H=3650 cho 0,33 | Cố định H theo nhóm sự kiện, chọn bằng backtest |
| P2 | Bằng chứng đã suy giảm hết vẫn được tính là "đã kiểm chứng" | H=1 ngày, ca cũ 30 ngày: trọng số ≈10⁻⁹, q=0,4999999998 (thực chất là prior), `resolved_events=1`, Quality vẫn được tính | Yêu cầu tổng trọng số tối thiểu; dưới ngưỡng thì `NO_RESOLVED_CASES` |
| P2 | q dùng như một con số chắc chắn | Một ca kiểm chứng đủ để tính Quality; không có khoảng bất định cho q | Ngưỡng số ca tối thiểu; báo khoảng tin cậy Beta của q |
| P2 | Một chuyến có ngày nằm trong kỳ lịch sử làm cả batch dừng | `ValueError: A frozen reference requires a load after the history cutoff` | Từ chối theo dòng, như hợp đồng đầu vào |
| P2 | Cửa sổ bảng giá viết cứng `2025-01-01`–`2025-10-31` | `src/historical_prices.py` | Lấy từ manifest; nếu không, bảng giá đứng yên khi có dữ liệu mới |
| P3 | Hiển thị `Quality=95.0` kèm `REVIEW` ở đúng biên | 9 ca fuzz: giá trị thật thấp hơn 95 ở chữ số thứ 28 | Làm tròn nhất quán trước khi so, hoặc hiển thị thêm chữ số |
| P3 | Giá sàn trong ví dụ đi kèm lại vượt envelope | Chào đúng `floor_usd` = $1.166,67: `ENVELOPE_REVIEW` | Ghi rõ trong tài liệu: ví dụ không có mức giá nào tự qua cổng |

Chưa có dữ liệu nào để hiệu chuẩn Quality: không có chi phí thực, không có ca sự kiện thật. Tài liệu đề xuất nói rõ điều này, và tôi đồng ý: hiện tại Quality là phép tính trên giả định, chưa phải xác suất đã kiểm chứng.

---

## 5. Trạng thái các lỗi P1 của bản review `15c385e`

| Lỗi | V2 |
|---|---|
| Thay artifact bằng bản nhân đôi giá, CLI vẫn chạy | **Đã sửa.** Thoát mã 1: `Manifest mismatch for selected artifact` |
| `--train-data` trỏ sang file đã sửa | **Đã sửa.** Thoát mã 1: `Manifest mismatch for selected training_data` |
| Gọi model trực tiếp với ngày ngoài horizon | **Còn mở.** 01/01/2027 vẫn ra $920,77, status `OK` |
| Tên điểm đi rỗng hoặc null | **Còn mở.** Vẫn ra $854,36, status `OK` |
| Gate replay và hợp đồng phục vụ lệch nhau | **Còn mở.** Toạ độ (0,0), 6.000 dặm, 500.000 lb: gate replay nhận, hợp đồng phục vụ từ chối |

Hai chỗ sửa chưa có test hồi quy đi kèm.

---

## 6. Tính khả thi của dự báo bid/ask 1–30 ngày

Không có dữ liệu bid/ask, nên không đo được trực tiếp. Phép đo gần nhất có thể làm: dự báo `posted_rate` trước h ngày khi **chưa biết `market_index` tương lai**. Bảy mốc cắt cuối tháng (tháng 3 đến tháng 9), mỗi mốc chấm 30 ngày kế tiếp.

| Số ngày tới | Biết index (không khả thi trước) | Index theo lịch | Index giữ mức 28 ngày | P50 tuyến |
|---|---:|---:|---:|---:|
| 1–7 | 1,67% | 2,05% | 2,10% | 4,32% |
| 8–14 | 1,86% | 2,45% | 2,35% | 4,43% |
| 15–21 | 2,20% | 2,70% | 2,43% | 4,68% |
| 22–30 | 2,50% | 3,43% | 3,08% | 4,92% |

Số trong bảng là MAPE, gộp 7 mốc cắt.

- **Sai số tăng dần theo kỳ hạn** và chủ yếu là sai số mức. Bias cả 30 ngày theo từng mốc dao động từ −2,43% đến +5,80% (index theo lịch) và −2,13% đến +4,24% (giữ mức). Một cửa sổ backtest đơn lẻ sẽ che mất điều này.
- **Giữ mức 28 ngày không hơn rõ dự báo theo lịch:** chênh MAE −$3,32 [−6,61; +0,06].
- **Model không biết index vẫn hơn P50 tuyến:** MAE thấp hơn $50,87 [47,60; 54,15], và phủ 100% chuyến so với 87,6%.
- **Lịch sử quá ngắn làm hỏng cả model:** với mốc cắt 31/03 (3 tháng train), model lệch +6,85% ngay cả khi biết index. Đây là cùng điểm yếu đã thấy ở fold 4 tháng.

Với bid/ask còn ba khó khăn mà dữ liệu hiện tại không trả lời được: chênh lệch bid–ask biến động thế nào, báo giá nào được ghi lại (chọn mẫu theo kết quả thắng/thua), và giá được biết lúc nào so với ngày vận chuyển.

### Điều kiện để bắt đầu V2 thật

1. **Dữ liệu.** Đúng danh sách trong `V2.md`, thêm `available_at` cho mọi báo giá và mọi lần sửa. Ghi cả báo giá thua, không chỉ báo giá chốt.
2. **Baseline phải thắng.** Báo giá gần nhất cùng nhóm; model giá đăng hiện tại cộng một chênh lệch cố định.
3. **Kiểm định.** Nhiều mốc cắt; báo sai số, bias có dấu và số mẫu theo từng kỳ hạn; pinball loss cho phân vị; ràng buộc bid ≤ ask.
4. **Quyết định.** Chỉ tuyên bố tối ưu lợi nhuận khi có mô hình xác suất thắng theo giá; trước đó chỉ là giá sàn bảo vệ biên.

---

## 7. Đối chiếu tuyên bố của V2 với kiểm chứng

| Tuyên bố | Nguồn | Kết quả |
|---|---|---|
| "Model dự báo bid/ask 30 ngày đang chờ dữ liệu" | `V2.md` | **Đúng.** Không có code hay dữ liệu bid/ask |
| Submission vẫn dùng `predicted_rate` | README | **Đúng.** Trùng từng byte với bản trước V2 |
| Không có `--sales-market` thì mọi chuyến `REVIEW / NO_MARKET_REPORT` | README | **Gần đúng.** 10.133 chuyến như vậy; 1.867 chuyến là `NO_HISTORICAL_REFERENCE` |
| Ví dụ: q = 40%, Quality 60%, giá sàn $1.166,67 | README, PDF, test | **Đúng** |
| `MARGIN_PASS` xác nhận điều kiện margin và envelope | README | **Đúng về cơ chế**; điều kiện margin do chính Sales khai (mục 4) |
| Bảng giá dashboard trùng bảng giá CLI | `generate_sales_reference.py` | **Đúng.** 10.133/10.133 P50 trùng; 1.867 chuyến thiếu ở cả hai |
| P50 là "giá nền" cho Sales | PDF, đề xuất | **Tính đúng, nhưng là mốc yếu:** MAPE 4,50% so với 1,29% của model (mục 3) |
| Hai lỗi manifest đã được xử lý | diff `predict.py` | **Đúng**, chưa có test hồi quy |
| "7/7 passing invariant tests" | README | **Đúng**; README chưa nhắc 7 unit test mới và test JS |

---

## 8. Việc nên làm, theo thứ tự

| Ưu tiên | Việc | Tiêu chí hoàn tất |
|---|---|---|
| **P0** | Bàn Sales neo vào `predicted_rate` và dải 90% của model; P50 thành thông tin đối chiếu | Ask mặc định bằng dự báo model; dải hiển thị có độ phủ đo được; có giá cho cả 12.000 chuyến |
| **P0** | Bỏ hoặc đổi tên dải P49–P51 | Không còn dải nào chứa giá thật dưới 5% số lần được trình bày như độ bất định |
| **P1** | Chuyển biên tối thiểu, ngưỡng, half-life, prior sang file policy có phiên bản | Sửa file báo cáo của Sales không đổi được các tham số này |
| **P1** | Cổng so giá chào với dải 90% của model | Giá $700 ở ví dụ `TE-000001` bị chuyển duyệt |
| **P1** | Đóng ba lỗi P1 còn mở và thêm test hồi quy cho hai lỗi đã sửa | Test thay artifact, ngày ngoài horizon, tên rỗng, parity hai gate đều chạy trong bộ test |
| **P2** | Ngưỡng trọng số bằng chứng tối thiểu cho q; khoảng bất định của q | Ca H=1 ngày, bằng chứng cũ 30 ngày cho `NO_RESOLVED_CASES` |
| **P2** | Từ chối theo dòng thay vì dừng cả batch; bỏ ngày viết cứng trong bảng giá | Một chuyến sai ngày không làm hỏng 11.999 chuyến còn lại |
| **P2** | README: lệnh chạy unit test, yêu cầu Node cho test JS | Người mới chạy được toàn bộ test theo README |
| **P2** | Commit phần V2 | Cây làm việc sạch; review gắn được với một SHA |
| **P3** | Thu dữ liệu bid/ask theo mục 6 | Có ít nhất vài chu kỳ thị trường trước khi train |

---

## Phụ lục. Cách chạy lại

```bash
S=$(mktemp -d)                      # bản sao sạch của cây làm việc V2
git ls-files -co --exclude-standard | while read f; do [ -f "$f" ] && mkdir -p "$S/$(dirname "$f")" && cp "$f" "$S/$f"; done
git show 15c385e:src/decision.py > /tmp/decision_15c385e.py
E=reports/review_v2_evidence
python -I $E/v01_reference_backtest.py $S $E          # P50 so với model, 4 fold (~1 phút)
python -I $E/v02_gate_and_p1_probes.py $S /tmp/decision_15c385e.py /tmp/v2_probe
python -I $E/v03_market_quality_fuzz.py $S
python -I $E/v03b_boundary_consistency.py $S
python -I $E/v04_horizon_feasibility.py $S            # kỳ hạn 1–30 ngày, 7 mốc cắt
JSC=/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc
$JSC $E/v05_js_tests.js -- $S                         # hoặc: node tests/test_sales_net.cjs
$JSC $E/v06_sales_desk_smoke.js -- $S
python -I $E/v07_money_and_fingerprint.py $S . $E
```

Môi trường: Python 3.13.12, cài từ `requirements.lock`. Log của lần chạy dùng trong báo cáo: `v00`–`v07` trong cùng thư mục; `v01_rows.csv.gz` giữ dự báo theo từng dòng. Thời gian chạy là của một lần trên máy thử nghiệm.
