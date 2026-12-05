# Spotter AI · Phản biện bản 87debaa

**Giữ hybrid HGB làm model chuẩn đối chiếu. Ưu tiên đưa Data Quality Gate và snapshot thị trường vào đường báo giá trước khi đổi model.** Rủi ro lớn nhất tìm được là cùng một chuyến có thể nhận giá khác nhau tùy batch, trong khi dashboard vẫn có thể hiển thị một dải giá rất hẹp. Khi cấp lại snapshot D−1 trong replay tuần 18–24/10, điểm trên giá đăng tăng từ 94,48% lên 98,22% với cùng model và cùng 1.054 nhãn. [Thử nghiệm phục hồi nguồn](critique_f913a36_evidence/a09_out.txt)

Commit `87debaadf83b512c23b2b2542728ea591b647e98` thêm một báo cáo và tám cặp script/log đánh giá model ở `f913a36`. Gate và dashboard replay đã có từ commit cha `c0667d4`. Các entry point huấn luyện, dự báo và artifact vẫn là của v1. Các số dưới đây dùng dữ liệu tổng hợp của assessment. Nhãn có đến hết 31/10/2025, theo USD/chuyến. [Bản phản biện đã hiệu đính](Spotter_AI_Critique_f913a36.md) · [Dashboard](Spotter_AI_Pricing_Dashboard.html)

## Bổ sung RCA từ bảng dữ liệu theo chuyến

Trên 9.379 chuyến có nhãn đạt gate tháng 9–10, MLP nền đạt 89,15% theo điểm 1−WAPE, MLP bổ sung index ngày trước đạt 97,72%. Khi giữ nguyên mạng đã fit và chỉ ép index về trung vị train, MAE tăng từ 53,86 lên 107,33 USD/chuyến. Đây là bằng chứng về giá trị của mức index theo ngày trong replay. Theo tiêu chí từng chuyến lệch tối đa ±5%, tỷ lệ đúng của MLP có D−1 là 92,56%. [PDF thiết kế và kết quả thử nghiệm](Thiet_ke_ML_du_bao_gia_cuoc.pdf) · [KPI và phép đối chứng](ml_data_kpis.json)

Chạy `python -m src.evaluate_tabular_mlp` để dựng lại bảng, kiểm tra KPI, chọn cấu hình trên validation và xuất mạng thử nghiệm. Sau đó chạy `python -m src.generate_pricing_dashboard` để cập nhật heatmap. Chọn “MLP · chưa có index” ở ngày 25/10 để tái hiện cảnh báo 88,40%. Kéo markdown 0–100% để xem độ lệch theo mẫu lịch sử trong khi dự báo model được giữ cố định. [Bảng 48.000 chuyến](ml_load_table.csv.gz) · [Dashboard replay](Spotter_AI_Pricing_Dashboard.html)

## Bốn phát hiện ảnh hưởng đến quyết định phát hành

| Ưu tiên | Bằng chứng ở bản được review | Kết quả sau kiểm tra và quyết định |
|---|---|---|
| P1 · Dải giá cho thành phố mới | A08 dùng các tập giữ lại thành phố khác nhau trên cùng tháng 9–10. Riêng ST_orig có **1.174/1.844** mã chuyến kiểm tra đã xuất hiện trong tập hiệu chuẩn của phép đo cũ. | Giữ cố định model đã loại tám thành phố khỏi train. Hiệu chuẩn trên 425 chuyến tháng 9 qua bốn thành phố, kiểm tra 458 chuyến tháng 10 qua bốn thành phố còn lại. Dải danh nghĩa 90% chứa **398/458 giá đăng, đạt 86,9%**, dưới mức nghiệm thu đề xuất 88%. Một lần chia chưa đủ để cam kết độ phủ cho thành phố mới. [Kết quả A08](critique_f913a36_evidence/a08_out.txt) |
| P1 · Hiệu chỉnh index nhìn thấy tương lai | A06 lấy trung bình thứ Hai, thứ Ba… trên cả train và validation, rồi dùng các mức này để đánh giá chính các ngày đó. Con số 0,08% còn là phép quy đổi từ sai số index. | Cố định mức theo thứ đến hết tháng 10 rồi chấm 61 ngày tháng 11–12. Độ nhạy log-giá ước tính trung bình giảm từ **1,122% xuống 0,052%** khi hiệu chỉnh. Quyết định dùng feature phải dựa thêm vào sai số giá có nhãn. Kết quả ở phần dưới nghiêng về D−1 gốc. [Kết quả A06](critique_f913a36_evidence/a06_out.txt) |
| P1 · Gate mới bảo vệ replay | `train.py` và `predict.py` đọc CSV rồi gọi model. Gate của replay yêu cầu cả `posted_rate`, trường chỉ có sau khi báo giá. Thử qua gate với một bản ghi cho thấy quãng đường 0 và loại xe lạ bị cách ly, trong khi index 9, tải trọng 480.000 lb và tọa độ (0,0) vẫn qua được kiểm tra đầu vào. | Tách hợp đồng đầu vào và hợp đồng nhãn. Đưa kiểm tra đơn vị, danh mục và địa lý vào đường phục vụ trước model. Đối chiếu 609 cờ RPM bằng `quote_signal` là bằng chứng để điều tra. Phải có nhãn từ nguồn độc lập để ước lượng báo nhầm, bỏ sót. [Gate](../src/data_quality.py) · [Train](../train.py) · [Predict](../predict.py) |
| P2 · Độ chắc chắn khi so model | Bốn fold có 37.785 lượt dự báo cho 28.488 chuyến riêng biệt. Bootstrap cũ lấy mẫu ngày độc lập giữa các fold, dù cùng chuyến tháng 8 và tháng 9 xuất hiện hai lần với hai mốc train. | Dùng cùng số lần lấy mẫu của một ngày ở mọi fold chứa ngày đó. Ridge đã chỉnh có RMSE cao hơn hybrid **0,49 USD/chuyến**, khoảng bootstrap 95% **0,28–0,71**. Khoảng này có điều kiện theo các tháng đã quan sát. Ridge đã được chọn tham số trên bốn fold đó, cần cửa sổ ngoài riêng để đổi model. [Phương pháp](critique_f913a36_evidence/review_statistics.py) · [So sánh](critique_f913a36_evidence/a08_out.txt) |

Ba báo giá Allentown ↔ New York thấp hơn **23,5–23,8% so với dự báo của biến thể bỏ hai feature hình học**. Cả ba nằm dưới dải RPM lịch sử. Điều này đủ để chuyển duyệt và xác minh tọa độ. Muốn biết khách thực sự được báo thấp bao nhiêu cần giá giao dịch của ba chuyến. Tương tự, mức giảm 9,04% qua giao năm được đo trên một chuyến Dry Van khi cố định thứ và index. [Thử nghiệm hình học](critique_f913a36_evidence/a07_out.txt) · [Thử nghiệm lịch](critique_f913a36_evidence/a03_out.txt)

## Gate, metadata và quyết định enrichment

Điểm mục tiêu là **100 × max(0, 1 − Σ|dự báo − giá đăng| / Σgiá đăng)** trên các nhãn hợp lệ. Ngưỡng **>95%** là mục tiêu nghiệp vụ đã giả định. Trong replay, 48.000 dòng qua gate đầu vào và 47.323 nhãn qua gate RPM. Khi vận hành cần ghi riêng tỷ lệ yêu cầu có dự báo và tỷ lệ dự báo đủ tuổi có nhãn đối soát. Mẫu số trong dashboard hiện bắt đầu sau bước cách ly đầu vào, do đó có thể che khuất tỷ lệ yêu cầu bị loại. [Cách tính](../src/generate_pricing_dashboard.py) · [Luồng ML hiện tại](Spotter_AI_ML_Pipeline.html)

| Tại bước nào | Quyết định đề xuất | Dấu vết để truy ngược từ báo giá |
|---|---|---|
| Tiếp nhận trước model | Kiểm tra ID trùng, ngày, đơn vị mile/lb/USD, tọa độ và địa lý của hai đầu tuyến, loại xe và khoảng giá trị của nguồn index. Sửa dấu tải trọng khi đã xác minh lỗi nguồn. Chuyển duyệt nếu điều kiện phục vụ thiếu bằng chứng. | ID báo giá và chuyến, nguồn, giá trị gốc/sau sửa, mã quy tắc, phiên bản schema và gate, quyết định nhận/sửa/cách ly. |
| Chọn điều kiện thị trường | Filter/Quote API đọc cấu hình bật/tắt trước suy luận. Chỉ dùng snapshot có `available_at ≤ as_of` và còn hạn. Nguồn tắt hoặc mất dẫn tới biến thể đã được kiểm định hoặc duyệt thủ công. | Thời điểm báo giá, ngày sự kiện, giờ nhận nguồn, ID/hash snapshot, trạng thái bật/tắt, lý do fallback, phiên bản feature, model và policy. CSV hiện chỉ có ngày. |
| Nhận kết quả và đo drift | Ghép báo giá với đúng loại nhãn và phiên bản nhãn. Đo theo tuyến, loại xe, tải trọng thiếu, thành phố mới và trạng thái index. Khi thiếu nhãn hoặc nguồn đang lỗi, khôi phục rồi phát lại cùng chuyến. | ID dự báo → model → snapshot → bản ghi nguồn, ID/giờ nhận và sửa nhãn, điểm từng nhóm, số chuyến đã nhận/đã chấm/đã có nhãn. |
| Khi sai số kéo dài | Hai cửa sổ 7 ngày liền nhau, không chồng lấn, mỗi cửa sổ ≥200 nhãn, độ phủ ≥95%, cả hai có điểm ≤95% và nguồn ổn định thì mở đánh giá enrichment/retrain. Chọn nguồn theo nhóm sai số, qua lại gate, fit đến cutoff và chấm cùng chuyến ngoài mẫu. | Mã sự cố, nhóm bị ảnh hưởng, phiên bản dữ liệu trước/sau, kết quả champion/challenger, quyết định chạy ngầm, phát hành hoặc giữ bản cũ. |

**Thử nghiệm enrichment đã chạy.** A09 fit hybrid một seed đến 30/06, hiệu chuẩn trung vị theo loại xe tháng 7–8 và chấm giá đăng tháng 9–10. Nhánh mất nguồn và nhánh cấp lại D−1 dùng chung model. Nhánh hiệu chỉnh theo thứ fit lại cùng kiến trúc với snapshot đã hiệu chỉnh, chỉ học từ dữ liệu trước ngày báo giá và đóng băng quy tắc khi hết train. Ba nhánh dùng cùng mã chuyến, cùng gate và giả định snapshot ngày trước sẵn sàng. [Script A09](critique_f913a36_evidence/a09_enrichment_replay.py) · [Log và hash dữ liệu](critique_f913a36_evidence/a09_out.txt)

| Chế độ | Điểm 11–17/10 · 1.074/1.087 nhãn | Điểm 18–24/10 · 1.054/1.075 nhãn | Điểm tháng 9–10 · 9.379/9.523 nhãn | MAE tháng 9–10 |
|---|---:|---:|---:|---:|
| Giả lập mất index | 94,39% | 94,48% | 95,96% | 95,24 USD |
| Cấp snapshot D−1 | **98,27%** | **98,22%** | **98,48%** | **35,95 USD** |
| D−1 hiệu chỉnh theo thứ | 98,01% | 97,95% | 98,36% | 38,67 USD |

Trong kịch bản mất nguồn, điểm gộp hai tháng vẫn vượt 95% dù cả hai tuần đều trượt. Hành động phù hợp là khôi phục snapshot. Biến thể hiệu chỉnh vượt 95% nhưng có MAE cao hơn 2,72 USD/chuyến so với D−1. Chưa có căn cứ phát hành biến thể này. Nhánh A09 chạy offline. Dashboard hiện đưa cảnh báo và hướng xử lý, còn việc nhận nhãn và tự khởi tạo job enrichment/retrain cần được nối vào hệ thống vận hành.

## Giá Sales, markdown và bộ lọc

Giữ **P50** làm giá đề xuất và **P49–P51** làm dải duyệt cân bằng. Khi người dùng kéo giá xuống dưới P49 hoặc lên trên P51, điều kiện tương ứng đổi thành `below_p49` hoặc `above_p51`. Điều kiện về độ tin cậy của mẫu đối chiếu được tính riêng. Nên hiển thị thêm dải dự báo 80%/90% cạnh P50 với độ phủ đo được theo nhóm. Dashboard hiện mới có dải cân bằng. [Dashboard giá](Spotter_AI_Pricing_Dashboard.html)

Mốc D−1 và D−7 dùng trung vị **giá đăng trên mỗi mile** của những chuyến qua lọc, nhân với số mile hiện tại. Markdown có dấu bằng `100 × (mốc − giá chào) / mốc`. Điểm sát giá bằng `max(0, 100 − |markdown|)`. Ví dụ Syracuse → Mobile, P50 là 2.415,80 USD và hai markdown là −0,32% và +1,23%. Mỗi mốc chỉ có một chuyến nên vẫn cần duyệt tham chiếu dù giá đang ở P50. [Số liệu và bộ lọc hiện có](Spotter_AI_V1_Review.md)

Hiện có chiều tuyến, bán kính hai đầu, loại xe, mile, tải trọng, độ lệch index, cửa sổ lịch sử và số mẫu tối thiểu. Muốn so **giá chốt** cần thêm nguồn giá chốt, thời điểm chốt và quy tắc thống nhất giá cơ bản/phụ phí. Khi có dữ liệu, ưu tiên thêm loại dịch vụ, thời gian đặt trước, số điểm dừng và phụ phí nhiên liệu. Mỗi bộ lọc mới cần hiển thị số mẫu còn lại để Sales biết khi nào mốc tham chiếu quá thưa.

Dashboard, Filter/Quote API và Model Service là ba ranh giới đề xuất. Dashboard đọc kết quả đã lưu. Filter/Quote API sở hữu điều kiện thị trường, phê duyệt giá và ghi nhật ký. Model Service nhận snapshot cố định, trả dự báo cùng phiên bản artifact. Điều kiện nghiệm thu đầu tiên là cùng chuyến, snapshot và phiên bản phải cho cùng giá khi gọi đơn lẻ, theo batch hoặc gọi lại. Repo hiện phục vụ bằng CLI và replay HTML. [Thiết kế dịch vụ](Spotter_AI_V1_Review.md)

## Hybrid, Ridge hay mạng nơ-ron?

Hybrid có RMSE trung bình **43,15 USD/chuyến**, Ridge đã chỉnh **43,64**. Lợi thế của hybrid tập trung ở fold train bốn tháng đầu, **48,93 so với 52,33 USD**. Ba fold sau Ridge đều nhỉnh hơn hoặc gần bằng. Thử bỏ tầng cây trong cấu hình gốc làm RMSE tăng 2,05 USD. Điều này cho thấy cây có học thêm tín hiệu residual, đồng thời một phần lợi thế mất đi khi chỉnh lại Ridge. [Ablation](critique_f913a36_evidence/a05_out.txt) · [Ridge đã chỉnh](critique_f913a36_evidence/a08_out.txt)

Ở thử nghiệm MLP trước đây trên tháng 9–10, hybrid một seed đạt RMSE **41,70**, MLP cập nhật đạt **43,39 USD/chuyến**. Hai cấu hình khác cả cách cập nhật tầng nền. Phép so chỉ đổi tầng residual, giữ cùng thiết kế giữ lại thành phố, cũng nghiêng về HGB (**43,06 so với 48,82** trên toàn bộ tập chấm của phép thử đó). Cập nhật MLP nhanh **4,6 lần** cho riêng bước fit residual. Để quyết định chuyển kiến trúc, cần đo thời gian từ khi nhận nhãn đến khi có artifact đạt chuẩn và sai số sau nhiều đợt cập nhật. Giữ MLP chạy ngầm là hợp lý. Ước tính phương sai từ 454 cặp chuyến chưa đủ để đặt giới hạn cải thiện 14% cho mọi kiến trúc. [Thiết kế thử MLP và kết quả](Spotter_AI_V1_Review.md)

**Kiểm chứng.** Đã chạy A01–A08 trên snapshot model `f913a36`, gồm 584.726 dòng dự báo theo cấu hình và fold ở A04. Chạy lại train và predict cho SHA-256 trùng ở artifact và hai file dự báo. Scorer xác nhận 12.000 chuyến validation và 31 dòng tháng 12 đúng định dạng. A09 chạy trên gate và replay của checkout hiện tại. Bước chấm độ chính xác tháng 11–12 vẫn cần nhãn từ Spotter. [Lệnh tái lập và log](Spotter_AI_Critique_f913a36.md#phụ-lục-a-cách-tái-lập-các-con-số)
