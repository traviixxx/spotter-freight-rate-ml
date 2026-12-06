# Tính khả thi của bản v2 đã publish (`7cbf321`) so với bản đầu (`f913a36`)

**Đối tượng.** Bản đầu là commit `f913a36` (model hybrid: Ridge + Thin-Plate Spline + HGB + Lane EB), hiện vẫn là model của nhánh `main`. Bản final là commit `7cbf321` trên nhánh `v2/bid-ask-forecast` (model `FreightRateModel`: log-Ridge + Thin-Plate Spline + Lane EB, cộng lớp quyết định cho Sales). Ngày đánh giá: 06/12/2026.

**Cách kiểm chứng.** Xuất `git archive 7cbf321` ra thư mục trống, dựng môi trường chỉ từ `requirements.lock`, chạy lại toàn bộ pipeline và test. So hai bản trên cùng 39.629 dòng dự báo ngoài mẫu. Chạy lại các phép thử của bản review trước trên commit đã publish. Script và log nằm trong [review_v2_final_evidence/](review_v2_final_evidence/).

**Giới hạn.** Dữ liệu chỉ có giá đăng (`posted_rate`) của tháng 1–10/2025. Không có bid, ask, giá chốt, chi phí thực hay kết quả thắng/thua, nên không phép đo nào ở đây nói về lợi nhuận. Tôi không mở dashboard bằng trình duyệt thật; logic bàn Sales được chạy với DOM giả. Nhãn tháng 11–12 do Spotter giữ, nên điểm chấm thật của hai bản chưa biết. Không tìm thấy video Loom trong repo ở cả hai bản.

---

## 1. Kết luận

**Bản final khả thi hơn bản đầu ở cả ba mục đích, nhưng lý do không phải độ chính xác. Hai model dự báo ngang nhau khi có từ sáu tháng dữ liệu. Phần hơn nằm ở an toàn phục vụ, khả năng tái lập và lớp quyết định cho Sales. Tên nhánh vẫn đi trước nội dung: bản final chưa dự báo bid/ask.**

| Mục đích | Bản đầu `f913a36` | Bản final `7cbf321` |
|---|---|---|
| Nộp assessment (dự báo giá đăng tháng 11–12) | Khả thi. Thiếu lock, thiếu test | **Khả thi, rủi ro thấp hơn.** Chạy lại ra đúng file nộp |
| Công cụ hỗ trợ Sales, có người duyệt | Không khả thi. Định giá cả đầu vào hỏng, không có lớp quyết định | **Khả thi có điều kiện.** Cần sửa 4 điểm ở mục 6 trước khi dùng với khách thật |
| Tự động duyệt báo giá | Không | Chưa. Cổng margin tin số do Sales tự khai |
| Dự báo bid/ask 1–30 ngày | Không | Chưa có. Thiếu dữ liệu, không thiếu code |

Sáu điểm chính:

- **Bản final chạy ổn và tái lập được.** 15 test Python, test JS, train, predict, score và 6 script sinh báo cáo đều chạy xong trên môi trường sạch. File nộp `validation_predictions.csv` trùng từng byte sau khi train lại.
- **Model của bản final không đổi so với lần đo trước.** 39.629 dự báo ngoài mẫu trùng tuyệt đối với bản `15c385e`. Các con số so sánh cũ vì vậy áp dụng nguyên vẹn cho bản đã publish.
- **Độ chính xác ngang nhau khi đủ dữ liệu.** Ở ba kỳ có từ sáu tháng train, chênh lệch MAE là −0,01 USD/chuyến [−0,15; +0,12]. Với bốn tháng train, bản đầu tốt hơn 4,42 USD/chuyến [3,52; 5,39].
- **An toàn phục vụ là khác biệt lớn nhất.** Trong 11 ca đầu vào hỏng, bản đầu định giá 7 ca (một ca ra 0 USD). Bản final từ chối 10 ca.
- **Hai phát hiện lớn của lần review trước đã được sửa.** Bàn Sales giờ neo vào dự báo của model ("Advanced") thay cho P50 lịch sử, và manifest không còn bị vượt qua.
- **Phát hiện mới: dải 90% trên đường Advanced chỉ đúng ở ngày vận chuyển.** Ở các ngày khác trên đường, độ phủ thật rơi xuống 49–78% trong vòng 1–4 ngày. Chi tiết ở mục 5.

---

## 2. Bản final có chạy và tái lập không

Có. Kết quả trên bản sao sạch ([f00](review_v2_final_evidence/f00_clean_room_out.txt)):

| Bước | Kết quả |
|---|---|
| `python -m unittest discover tests` | 8/8 đạt |
| `python tests/test_invariants.py` | 7/7 đạt |
| `tests/test_sales_net.cjs` | Đạt (chạy bằng JavaScriptCore, máy không có Node) |
| `train.py --validate` | Xong trong 81 giây; fit model 0,70 giây |
| `predict.py`, `score.py`, `predict.py --sales-market` | Xong; 12.000 dự báo, 31 điểm tháng 12 |
| 6 script sinh dashboard và báo cáo | Đều thoát với mã 0 |

Sau khi train lại và sinh lại, năm file đầu ra trùng từng byte với bản đã commit: file nộp, dữ liệu biểu đồ tháng 12, bảng quyết định, dữ liệu dashboard và trang mitigation. Hai file khác (`sales_reference.js`, `inference_summary.json`) chỉ lệch ở mã băm của artifact.

Một điểm nhỏ: file model `.joblib` không trùng từng byte sau khi train lại (mã băm `373ad89…` thành `12338f7…`), dù dự báo trùng tuyệt đối. Hệ quả là manifest chỉ khớp với artifact đã commit. Ai train lại phải dùng manifest do chính lần train đó ghi ra.

Script kiểm tra của chính nhánh, `v08_release_check.py`, cho kết quả khớp với `V2.md`: 12.000 mã chuyến khớp, P50 có MAPE 4,50%, model 1,29%.

---

## 3. Độ chính xác trên cùng chuyến

Bốn kỳ kiểm định mở rộng dần; kỳ F1 train trên bốn tháng, F4 trên tám tháng. Nguồn: [f03](review_v2_final_evidence/f03_out.txt).

| Kỳ | Số chuyến | RMSE bản đầu | RMSE bản final | MAE bản đầu | MAE bản final |
|---|---|---|---|---|---|
| F1 | 9.571 | 48,93 | 61,18 | 33,53 | 37,94 |
| F2 | 9.538 | 41,14 | 41,32 | 28,43 | 28,58 |
| F3 | 9.297 | 41,07 | 40,54 | 28,51 | 28,22 |
| F4 | 9.379 | 41,46 | 41,57 | 28,60 | 28,70 |

Chênh lệch MAE (final trừ đầu, USD/chuyến), bootstrap ghép cặp theo ngày:

| Phạm vi | Chênh lệch | Khoảng 95% | Đọc là |
|---|---|---|---|
| Cả bốn kỳ | +1,10 | [+0,86; +1,36] | Bản đầu hơn, do F1 kéo |
| F2–F4 (từ 6 tháng train) | −0,01 | [−0,15; +0,12] | Không phân biệt được |
| F1 (4 tháng train) | +4,42 | [+3,52; +5,39] | Bản đầu hơn rõ |
| 8 thành phố chưa từng thấy | −0,52 | [−1,37; +0,34] | Không phân biệt được |

Kiểm định Diebold-Mariano trên F4 cho p = 0,49, cùng kết luận với bootstrap.

**Ý nghĩa cho file nộp.** File nộp được train trên đủ mười tháng, tức ở vùng hai model ngang nhau. Hai bộ dự báo tháng 11–12 có tương quan 0,99998 và lệch nhau trung vị 0,22%. Dữ liệu hiện có không cho phép nói bản nào sẽ được điểm cao hơn trên nhãn ẩn; chênh lệch kỳ vọng nhỏ hơn nhiễu giữa các kỳ.

**Ý nghĩa cho vận hành.** Nếu mở thị trường mới với dưới sáu tháng lịch sử, bản final yếu hơn. Thành phần HGB của bản đầu đáng giữ làm phương án đối chứng cho trường hợp đó. Phép đo này chưa chỉ ra nguyên nhân của khoảng cách ở F1.

---

## 4. An toàn phục vụ và vận hành

Nguồn: [f05](review_v2_final_evidence/f05_serving_checks_out.txt) cho bản final, [c03_orig.txt](compare_baseline_vs_main_evidence/c03_orig.txt) cho bản đầu.

| Phép thử | Bản đầu | Bản final |
|---|---|---|
| 11 ca đầu vào hỏng | Định giá 7 ca, ném lỗi 2 ca, từ chối 2 ca | Từ chối 10 ca; còn sót ngày năm 2027 |
| Quãng đường bằng 0 | Báo giá 0 USD | Từ chối |
| Chỉ số thị trường sai đơn vị (×10) | Báo giá 2.251 USD (đúng là ~855) | Từ chối |
| Lô 20 dòng có 2 dòng hỏng | Cả lô lỗi | 18 dòng có giá, 2 dòng trống |
| Cùng một chuyến, gọi lẻ so với gọi theo lô | Lệch tới 0,77% | Trùng tuyệt đối |
| Cùng chuyến, 31/12 sang 01/01 | −9,57% | −2,73% |
| Ba báo giá Allentown ↔ New York | 154,67–160,12 USD | 196,83–203,17 USD |
| Thời gian fit mỗi kỳ | 15–51 giây | 0,4–0,6 giây |
| Kích thước artifact | 4,0 MB | 0,56 MB |
| Test tự động | Không có | 15 test Python, 1 file test JS |
| Khoá phụ thuộc | Không có | `requirements.lock` |
| Kiểm tra artifact trước khi dự báo | Không có | Manifest: đổi artifact hoặc dữ liệu train thì dừng |
| Dải dự báo, chốt chặn giá bất thường | Không có | Dải 90% theo nhóm tin cậy; chốt chặn envelope |

Cái giá của bản final là kích thước: 180 file so với 29, mã Python ở gốc và `src/` tăng từ 1.759 lên 3.831 dòng. Phần tăng chủ yếu là hợp đồng đầu vào, lớp quyết định và test, không phải model. Model tự nó đơn giản hơn (bỏ HGB).

---

## 5. Phần Sales của v2

Bản đầu không có phần này, nên ở đây chỉ đánh giá bản final.

### Đã sửa so với lần review trước

| Phát hiện cũ | Trạng thái ở `7cbf321` | Bằng chứng |
|---|---|---|
| Bàn Sales neo vào P50 lịch sử, kém model 3,5 lần | **Đã sửa.** Mốc là giá Advanced; P50 chỉ còn là thông tin tham khảo | [f02](review_v2_final_evidence/f02_out.txt) |
| 15,6% chuyến không có mốc giá | **Đã sửa.** Advanced có cho 12.000/12.000 chuyến; P50 có cho 10.133 | [f01](review_v2_final_evidence/f01_out.txt) |
| Ô ask điền sẵn một con số | **Đã sửa.** Ô để trống; Sales tự nhập hoặc bấm dùng giá Advanced | f02 |
| Thiếu giá chào vẫn ra quyết định margin | **Đã sửa.** Trả `NO_QUOTE_PRICE`, có test riêng | [f04](review_v2_final_evidence/f04_reprobe_out.txt) |
| Đổi artifact hoặc dữ liệu train vẫn chạy | **Đã sửa.** Thoát mã 1 với "Manifest mismatch" | f04 |

Kiểm tra bàn Sales bản final bằng DOM giả: mốc trên ngày vận chuyển bằng đúng `predicted_rate` đã nộp cho cả 12.000 chuyến. Markdown tính riêng so với Advanced và so với P50. Chuyến qua thành phố mới vẫn có giá Advanced. Trang mitigation nhúng nguyên văn `sales_economics.js`, nên hai trang không thể lệch công thức.

### Phát hiện mới: dải 90% ngoài ngày vận chuyển

Đường Advanced chạy lại model cho cùng một chuyến trên 61 ngày của tháng 11–12. Nó chỉ đổi ngày và giữ nguyên chỉ số thị trường của chính chuyến đó. Chú thích biểu đồ ghi vùng tô là "khoảng dự báo mục tiêu 90% cho từng ngày".

Ở ngày vận chuyển, điều này đúng: độ phủ đo được là 89,4%. Ở các ngày khác thì không, vì chỉ số thị trường của ngày đó khác với chỉ số đang gắn trên chuyến. Đo trên 9.243 chuyến có nhãn của tháng 9–10 (model train đến 31/08), thay chỉ số của chuyến bằng chỉ số của ngày cách đó k ngày:

| Chỉ số lấy từ | Độ phủ thật của dải "90%" | MAPE | Nửa bề rộng cần để phủ 90% |
|---|---|---|---|
| Chính ngày vận chuyển | 89,4% | 1,21% | ±2,46% (đang dùng) |
| Cách 1 ngày | 78,1% | 1,57% | ±3,27% |
| Cách 2 ngày | 59,5% | 2,19% | ±4,28% |
| Cách 3 ngày | 49,2% | 2,61% | ±4,98% |
| Cách 4 ngày | 48,5% | 2,64% | ±5,07% |
| Cách 7 ngày | 83,4% | 1,40% | ±2,99% |
| Cách 14 ngày | 78,7% | 1,55% | ±3,25% |
| Cách 28 ngày | 71,0% | 1,82% | ±3,56% |

Độ phủ hồi lại ở 7 và 14 ngày vì chỉ số có chu kỳ theo thứ trong tuần. Một phép thử nội bộ trên tháng 11–12 cho cùng hình ảnh: khi cấp cho model chỉ số đúng của ngày kia, dự báo của chính nó nằm ngoài dải đã vẽ ở 27,1% số cặp (0,0% khi cùng thứ, 31,2% khi khác thứ).

**Hệ quả.** Sales nhìn đường này để trả lời "nếu dời chuyến sang thứ Ba tuần sau thì giá bao nhiêu" sẽ thấy một dải hẹp hơn thực tế, tới hai lần ở khoảng cách 3–4 ngày. Điểm giữa không lệch có hệ thống (bias dưới 0,25%); cái sai là độ tự tin.

**Cách sửa, từ rẻ đến đắt.**
1. Chỉ vẽ dải ở ngày vận chuyển và đổi chú thích thành "kịch bản đổi ngày, giữ nguyên chỉ số thị trường của chuyến".
2. Giữ dải nhưng nới theo khoảng cách ngày, dùng cột cuối của bảng trên (tính lại từ dữ liệu, tách theo thứ trong tuần).
3. Với ngày khác, thay chỉ số của chuyến bằng dự báo chỉ số của ngày đó, rồi hiệu chỉnh dải cho đúng cách dùng này.

---

## 6. Những điểm còn mở ở bản final

Chạy lại trên `7cbf321` ([f04](review_v2_final_evidence/f04_reprobe_out.txt), [f05](review_v2_final_evidence/f05_serving_checks_out.txt)). Bốn điểm đầu cần sửa trước khi dùng với khách thật.

| # | Vấn đề | Kết quả đo | Mức |
|---|---|---|---|
| 1 | Dải 90% của đường Advanced ngoài ngày vận chuyển | Độ phủ thật 49–78% trong 1–4 ngày | P1 |
| 2 | Giới hạn ngày chỉ chặn ở CLI | Gọi thẳng model cho ngày 01/01/2027: trạng thái OK, giá 920,77 USD | P1 |
| 3 | Điểm đi để trống vẫn có giá | `pickup` rỗng hoặc `None`: trạng thái OK, giá 854,36 USD | P1 |
| 4 | Tham số chính sách nằm trong file của Sales | Đặt biên tối thiểu bằng 0 thì qua cổng; tự khai chi phí 500 thì giá 700 USD qua cổng; đổi half-life làm xác suất chạy từ 0,33 đến 0,50 | P1 |
| 5 | Cổng margin không so giá chào với dải của model | Giá chào chỉ được so với envelope lịch sử của tuyến, không so với dải 90% của model | P2 |
| 6 | Cổng replay lỏng hơn hợp đồng phục vụ | Toạ độ (0,0), 6.000 dặm, 500.000 lb: replay nhận, phục vụ từ chối | P2 |
| 7 | Một chuyến sai ngày làm hỏng cả lô quyết định | Một chuyến có ngày nằm trong kỳ lịch sử: cả lô ném `ValueError` | P2 |
| 8 | Chưa có dự báo bid/ask | Không có dữ liệu bid, ask, giá chốt | Ngoài phạm vi code |

Về điểm 4: phép tính Quality đúng (đã fuzz 20.000 ca ở lần review trước). Vấn đề là người được kiểm soát cũng là người đặt ngưỡng. Biên tối thiểu, half-life và ngưỡng 95% nên nằm ở cấu hình phía hệ thống; Sales chỉ khai sự kiện, nguồn và chi phí.

---

## 7. Khả thi theo từng mục đích

**Nộp assessment.** Cả hai bản đều có đủ phần nộp kiểm được trong repo: code, hướng dẫn chạy, `validation_predictions.csv` đúng định dạng với 12.000 dòng, báo cáo PDF/DOCX có phần chia dữ liệu và biểu đồ tháng 12 từ `score.py`. Bản final an toàn hơn vì người chấm chạy lại sẽ ra đúng file đã nộp và có test để xem. Video Loom không nằm trong repo ở cả hai bản; repo chỉ có kịch bản.

**Công cụ hỗ trợ Sales, có người duyệt.** Bản đầu không dùng được: nó báo giá cho đầu vào hỏng và cùng một chuyến ra giá khác nhau tuỳ lô. Bản final dùng được ở dạng thí điểm sau khi sửa điểm 1–4 của mục 6. Lựa chọn "chọn v2 cho luồng Sales phê duyệt báo giá" trong `V2.md` hợp lý, với hai lưu ý. Lý do chọn là an toàn phục vụ và lớp quyết định, không phải MAE. Và Quality là xác suất theo giả định chi phí của Sales, chưa được đối chiếu với chi phí thật.

**Tự động duyệt.** Chưa. Cần nhật ký giá chốt và chi phí thực để kiểm tra Quality có đúng với thực tế không.

**Dự báo bid/ask 1–30 ngày.** Chưa có ở cả hai bản. Thứ gần nhất đo được là dự báo giá đăng khi chưa biết chỉ số tương lai (lần review trước, cùng model): MAPE 2,05% ở 1–7 ngày, tăng lên 3,43% ở 22–30 ngày, so với 1,67–2,50% khi biết chỉ số. Sai số này là sai mức và đổi dấu theo chu kỳ thị trường. Muốn làm bid/ask thật cần bắt đầu ghi nhật ký: thời điểm, bên đưa giá, tuyến, tải, giá, kết quả, giá chốt.

---

## 8. Việc nên làm, theo thứ tự

1. Sửa chú thích và dải của đường Advanced (mục 5). Phương án 1 chỉ là đổi nhãn và bỏ vùng tô ngoài ngày vận chuyển.
2. Đưa giới hạn ngày (`valid_until` trong manifest) vào `model.predict`, để mọi đường gọi đều bị chặn.
3. Từ chối `pickup` hoặc `delivery` rỗng trong hợp đồng đầu vào; thêm một ca vào `test_malformed_inputs_are_refused`.
4. Chuyển biên tối thiểu, half-life và ngưỡng Quality ra khỏi file của Sales. Thêm so sánh giá chào với dải 90% của model.
5. Dùng chung một bộ quy tắc cho cổng replay và hợp đồng phục vụ.
6. Cô lập lỗi theo dòng trong `sales_decisions`, như `predict` đã làm.
7. Bắt đầu ghi nhật ký báo giá và kết quả. Đây là điều kiện cho cả việc kiểm tra Quality lẫn dự báo bid/ask.
8. Nếu phải phục vụ thị trường có dưới sáu tháng lịch sử: chạy thành phần HGB của bản đầu làm đối chứng trước khi quyết định.

---

## 9. Cập nhật: bốn điểm P1 đã sửa trong cây làm việc

Sau bản đánh giá này, bốn điểm P1 của mục 6 đã được sửa trên cây làm việc của `7cbf321` (chưa commit). Các mục 1–8 ở trên vẫn mô tả commit `7cbf321`.

| # | Sửa thế nào | Kết quả đo lại |
|---|---|---|
| 1 | Biểu đồ Advanced chỉ vẽ khoảng 90% tại ngày vận chuyển; các ngày khác ghi là "kịch bản đổi ngày". Sửa cả chú thích, README và hình trong PDF mô tả model | Không còn vùng tô; đúng 1 trong 61 dòng có khoảng ([f07](review_v2_final_evidence/f07_out.txt)) |
| 2 | Hợp đồng đầu vào từ chối ngày quá 61 ngày sau ngày train cuối (`INPUT_DATE_BEYOND_HORIZON`). Backtest phải tắt tường minh bằng `enforce_horizon=False` | Gọi thẳng model cho 01/01/2026 và 01/01/2027: `REJECTED`; 31/12/2025 vẫn có giá ([f06](review_v2_final_evidence/f06_out.txt)) |
| 3 | Từ chối `pickup` hoặc `delivery` rỗng, thiếu hoặc chỉ có khoảng trắng (`INPUT_LOCATION_MISSING`) | Bốn ca thử đều `REJECTED`; lô 5 dòng có 1 dòng rỗng vẫn định giá 4 dòng còn lại (f06) |
| 4 | Biên tối thiểu, half-life và ngưỡng Quality chuyển vào `DEFAULT_POLICY` trong `src/market_quality.py`. Báo cáo Sales mang các trường này nhận `INVALID_MARKET_DATA` | `min_margin=0`, `half_life_days=1`, `target_quality=0.5` trong báo cáo: đều `REVIEW` (f06) |

Không đổi sau khi sửa: file nộp, dữ liệu biểu đồ tháng 12, bảng quyết định, dữ liệu dashboard và trang mitigation trùng từng byte; 919/921 giá trị metric trùng (hai giá trị lệch là thời gian fit và mã băm artifact) ([f09](review_v2_final_evidence/f09_clean_room_after_fix_out.txt)). Artifact và manifest đã commit được giữ nguyên, vì giới hạn ngày dùng ngày train cuối đã có sẵn trong artifact.

Còn lại, có chủ ý:

- Chi phí vẫn do Sales khai. Tự khai chi phí 500 USD thì giá 700 USD vẫn qua cổng (f06). Chặn ca này cần so giá chào với dải của model, tức điểm 5 của mục 6.
- Ba giá trị chính sách mặc định (10%, 30 ngày, 95%) lấy từ file ví dụ cũ. Chúng cần người có thẩm quyền xác nhận.
- `SCHEMA_VERSION` và `GATE_VERSION` chưa tăng, để manifest đã commit không lệch với code. Nên tăng ở lần train lại kế tiếp.
- Chuyến thiếu chỉ số thị trường dùng chỉ số dự báo theo từng ngày, nên với các chuyến đó khoảng theo ngày có cơ sở hơn. Biểu đồ vẫn chỉ vẽ ở ngày vận chuyển cho mọi chuyến, để có một quy tắc duy nhất.

## Phụ lục. Cách chạy lại

```bash
git archive 7cbf321 | tar -x -C /tmp/v2final            # bản final
git archive f913a36 | tar -x -C /tmp/first              # bản đầu
python -m venv /tmp/lockenv && /tmp/lockenv/bin/pip install -r /tmp/v2final/requirements.lock

# f01: đường Advanced và độ phủ của dải ngoài ngày vận chuyển
python -I reports/review_v2_final_evidence/f01_advanced_curve.py /tmp/v2final
# f02: bàn Sales và trang mitigation, không cần trình duyệt (macOS JavaScriptCore)
jsc reports/review_v2_final_evidence/f02_sales_desk_final.js -- /tmp/v2final
# f03: bản đầu so với bản final trên cùng chuyến
#      p_*.csv: c01_dump_predictions.py <bản xuất> <orig|refactor> <out.csv>, chạy cho f913a36, 7cbf321 và 15c385e
python -I reports/review_v2_final_evidence/f03_first_vs_final.py /tmp/v2final p_first.csv p_final.csv p_15c385e.csv
# f04: chạy lại các phép thử P1 và cổng margin
python -I reports/review_v2_evidence/v02_gate_and_p1_probes.py /tmp/v2final <decision.py của 15c385e> /tmp/probe
# f05: các phép thử phục vụ
python -I reports/compare_baseline_vs_main_evidence/c03_serving_checks.py /tmp/v2final refactor /tmp/s_final
python -I reports/compare_baseline_vs_main_evidence/c03_serving_checks.py /tmp/first orig /tmp/s_first
```

| File | Nội dung |
|---|---|
| `f00_clean_room_out.txt` | Test, pipeline và so mã băm trên bản sao sạch |
| `f01_advanced_curve.py`, `f01_out.txt` | Mốc Advanced và độ phủ của dải theo khoảng cách ngày |
| `f02_sales_desk_final.js`, `f02_out.txt` | Chạy bàn Sales bản final với DOM giả |
| `f03_first_vs_final.py`, `f03_out.txt` | Xác nhận model không đổi; so hai bản theo kỳ, bootstrap, DM |
| `f04_reprobe_out.txt` | Trạng thái các phát hiện cũ trên `7cbf321` |
| `f05_serving_checks_out.txt` | 11 ca đầu vào hỏng, lô so với lẻ, vách giao năm |
| `f06_p1_fix_probes.py`, `f06_out.txt` | Bốn phép thử P1 chạy lại trên cây đã sửa, dùng artifact đã commit |
| `f07_chart_after_fix.js`, `f07_out.txt` | Biểu đồ Advanced sau khi sửa, dữ liệu thật, DOM giả |
| `f08_tests_after_fix_out.txt` | 10 test unittest, 8 test bất biến, 2 file test JS |
| `f09_clean_room_after_fix_out.txt` | Toàn bộ pipeline trên bản sao sạch của cây đã sửa |
