# Quality động từ thông tin Sales và quyết định giá theo lợi nhuận

Ngày: 06/12/2026. CLI predict.py đã triển khai q, Quality, giá sàn và chuyển duyệt cho snapshot JSON. Cần dữ liệu chi phí và kết quả chốt thực tế để hiệu chuẩn. Phạm vi: doanh nghiệp bán dịch vụ vận chuyển cho khách và mua năng lực vận chuyển từ nhà cung cấp. Nếu vai trò thương mại khác, phải đổi định nghĩa doanh thu/chi phí tương ứng.

## 1. Vấn đề cần giải quyết

Model hiện dự báo `posted_rate`. CSV chưa có chi phí thực hiện, giá chốt, toàn bộ phụ phí và lịch sử win/loss. Vì vậy độ chính xác giá đăng chưa chứng minh được lợi nhuận, cũng chưa chứng minh giá tối ưu để chốt đơn.

Giữ P50 làm giá nền có phiên bản. Sales bổ sung thông tin thị trường trước quyết định để cập nhật các kịch bản chi phí/doanh thu. Tách ba đại lượng:

- q: xác suất một kịch bản thị trường xảy ra trong phạm vi và horizon đã khai báo.
- Q(p): xác suất giá chào p đạt biên lợi nhuận tối thiểu.
- K: hệ số nhân giá nền, có thể nhỏ hơn, bằng hoặc lớn hơn 1; không phải xác suất.

## 2. Ước lượng động xác suất kịch bản từ case do Sales ghi nhận

Mỗi case có một mệnh đề kiểm chứng được, ví dụ: “Trong 7 ngày tới, trên tuyến X, loại xe Y, số nhà xe sẵn sàng nhận tải dưới ngưỡng Z”. Case phải lưu timestamp biết tin, nguồn, bằng chứng, phạm vi, horizon, tiêu chí kiểm chứng và thời điểm hết hạn. Kết quả z_i = 1 nếu mệnh đề đúng, 0 nếu sai; chưa có kết quả thì không cập nhật như một thất bại.

Chỉ gộp các case tương đương về loại sự kiện, nguồn và horizon. Nhiều người báo cùng một sự kiện được gom thành một cụm, không tính là nhiều thử nghiệm độc lập.

Với prior Beta(alpha_0, beta_0), dùng cập nhật có trọng số thời gian:

\[
w_i(t)=2^{-(t-t_i)/H},\qquad
\alpha_t=\alpha_0+\sum_{i\in D_t}w_i(t)z_i,\qquad
\beta_t=\beta_0+\sum_{i\in D_t}w_i(t)(1-z_i).
\]

\[
q_t=\frac{\alpha_t}{\alpha_t+\beta_t}.
\]

D_t chỉ gồm kết quả đã biết tại thời điểm t; t_i là thời điểm case được ghi nhận. H là thời gian bán rã của bằng chứng, phải chọn qua backtest. Không được dùng mọi nhận định của một Sales cho mọi sự kiện như một xác suất chung.

Khi w_i=1 và giả định các case Bernoulli có xác suất chung phù hợp, đây là cập nhật Beta–Binomial thông thường. Khi có suy giảm trọng số, đây là quy tắc Bayesian có trọng số được đề xuất cho vận hành; không tự có bảo đảm hiệu chuẩn của mô hình tĩnh. Cần đo calibration và Brier score trên các case về sau. Với sự kiện mới hoàn toàn, prior là giả định chứ chưa phải độ tin cậy đã kiểm chứng.

q_t là xác suất dự báo của một nhóm case tương đương. Không phải “điểm uy tín của Sales” có thể nhân vào giá. Khi cần dùng thông tin đặc thù của từng case, phải phân nhóm hoặc mô hình hóa q theo đặc trưng case; công thức nhóm đơn giản là điểm bắt đầu.

Độ tin cậy của thông tin hiện tại còn phụ thuộc bằng chứng và độ mới. Thông tin hết hạn/nguồn mất/không thể đối chiếu phải chuyển UNKNOWN hoặc yêu cầu cập nhật, không tự coi sự kiện không xảy ra. Sales được sửa giả thuyết có phiên bản, không được tự sửa kết quả kiểm chứng để nâng q.

## 3. Quality theo mục tiêu lợi nhuận

Định nghĩa p là doanh thu thuần trên chuyến, C là tổng chi phí liên quan trên cùng cơ sở kế toán, m là biên lợi nhuận tối thiểu trên doanh thu (0 <= m < 1):

\[
\text{margin}=\frac{p-C}{p}.
\]

Gọi A là kịch bản thị trường, F_0(c) = P(C <= c | không có A, thông tin hiện có), F_1(c) = P(C <= c | có A, thông tin hiện có). Hai phân phối phải được ước lượng hoặc khai báo thành giả định có căn cứ; chỉ biết tên sự kiện chưa đủ suy ra tác động chi phí.

\[
F_C(c)=(1-q_t)F_0(c)+q_tF_1(c).
\]

**Công thức Quality để quyết định báo giá:**

\[
\boxed{Q_t(p)=100\Pr\left(\frac{p-C}{p}\ge m\mid I_t\right)
=100\left[(1-q_t)F_0((1-m)p)+q_tF_1((1-m)p)\right].}
\]

I_t là toàn bộ thông tin có sẵn tại thời điểm báo giá, gồm thông tin Sales. Q có ý nghĩa xác suất có điều kiện trên mô hình và giả định; chỉ được gọi là đã hiệu chuẩn sau khi kiểm tra trên các kết quả thực tế mới. Q không phải accuracy giá, không phải xác suất chốt đơn.

Với nhiều kịch bản loại trừ nhau và phủ hết các trường hợp đã mô hình hóa: F_C(c) = sum_j pi_j F_j(c), sum_j pi_j = 1. Các sự kiện có thể đồng thời xảy ra cần kịch bản kết hợp hoặc mô hình phụ thuộc; không cộng xác suất rời rạc một cách tùy ý.

## 4. Quy tắc 95% và hệ số nhân P50

Nếu yêu cầu kinh doanh là xác suất đạt margin ít nhất gamma = 0.95:

\[
p_{\min}=\frac{F_C^{-1}(0.95)}{1-m},\qquad
\boxed{K_{\min}=\frac{p_{\min}}{P50}.}
\]

p_min là giá sàn theo rủi ro đã mô hình hóa, không phải giá bán tối ưu. Nếu yêu cầu nghiêm ngặt >95% thay vì >=95%, phải đặt mức gamma lớn hơn 0.95 hoặc kiểm tra Q(p)>95 rõ ràng, nhất là với phân phối rời rạc.

Gate tự động:

\[
G=\mathbf1(\text{đủ dữ liệu và mô hình tác động hợp lệ})
\mathbf1(Q_t(p)\ge95)
\mathbf1(\text{đạt các điều kiện thương mại bắt buộc}).
\]

- Q < 95: chuyển duyệt, tăng giá hoặc giảm rủi ro/chi phí theo biện pháp cụ thể.
- Không phân tích được sự kiện: Q = UNKNOWN, G = 0, chuyển duyệt. Không bịa Q = 94% hoặc ép giá xuống 0.95 x P50.
- Nếu bắt buộc giao diện có điểm số thấp hơn 95 cho mọi ca UNKNOWN, điểm đó phải mang tên điểm chính sách, tách khỏi xác suất Q. Khuyến nghị hiển thị UNKNOWN trực tiếp.
- Phê duyệt ngoại lệ là chấp nhận rủi ro có ghi nhận; không làm xác suất Q tự tăng.

## 5. Ví dụ minh họa, không phải kết quả từ dataset

P50 = 1.000 USD; yêu cầu margin m = 10%. Có hai kịch bản đã giả định:

- Xác suất 80%: C = 900 USD.
- Xác suất 20%: C = 1.050 USD.

Ở p = 1.000, chi phí tối đa để đạt margin là 900. Do đó Q(1.000) = 80%, dù giá chào đúng P50.

Để Q >=95% theo phân phối hai điểm này, cần bao phủ cả kịch bản chi phí 1.050:

\[
p_{\min}=1050/0.9=1166.666\ldots,\quad
K_{\min}=1.166666\ldots.
\]

Làm tròn giá lên cent: 1.166,67 USD. Q nhảy lên 100% trong mô hình hai kịch bản này; không có nghĩa mọi chi phí thực tế đã được bảo đảm. Phải kiểm tra còn kịch bản/phụ phí bị bỏ sót hay không.

Sales có ba hướng thực tiễn: báo giá cao hơn nếu khách chấp nhận; chốt giá mua/phụ phí để giảm phân phối chi phí; hoặc xin duyệt margin thấp hơn. Không chỉnh q tùy ý chỉ để vượt gate.

## 6. Lợi nhuận và khả năng chốt đơn

Tăng giá tùy ý sẽ tăng Q nhưng có thể mất khách. Nếu có dữ liệu win/loss, mục tiêu là:

\[
p^*=\arg\max_{p\in\mathcal P}
\Pr(\text{win}\mid p,x,I_t)
\left[p-E(C\mid\text{win},p,x,I_t)\right],
\]

với ràng buộc Q(p)>=95 nếu chính sách yêu cầu. Phải điều kiện hóa chi phí theo win khi thắng/thua và chi phí có phụ thuộc; không mặc định độc lập. Các phí chào giá phát sinh dù không thắng cần thêm vào hàm mục tiêu nếu đáng kể.

Chưa có dữ liệu win/loss thì chỉ triển khai giá sàn bảo vệ margin và quyền duyệt. Không tuyên bố tối ưu lợi nhuận kỳ vọng. Cần bổ sung ít nhất giá chào, giá chốt, chi phí mua, phụ phí, win/loss, thời điểm báo/nhận kết quả, event_id và hành động giảm thiểu rủi ro.

## 7. Tháng 12 với hệ số thị trường bằng 1

P50 = median(posted_rate) trên các chuyến cùng pickup, delivery và equipment qua gate từ 01/01 đến 31/10/2025. Giá tính theo USD mỗi chuyến. Hệ số K = 1 giữ đúng P50 này. Khi thiếu nhóm tham chiếu, giá nền để trống và chuyển duyệt. Kết quả hồi quy được xuất ở predicted_rate. Webpage hiển thị mã dòng trung vị, số mẫu và dải P49–P51. Sales chỉnh giá ask và điều kiện chi phí theo loại hàng để xác định lãi, tải tối đa và phản giá.

Phần nghiệp vụ bổ sung kịch bản, đánh giá lợi nhuận và hành động giảm thiểu. Phần số học chịu trách nhiệm tính đúng theo hợp đồng dữ liệu, giả định, model và policy đã khóa. Cả hai phải lưu dấu vết; không chuyển mọi sai số của model nền sang trách nhiệm của Sales.

## 8. Vòng cập nhật tối thiểu

Sales tạo event có thời điểm và phạm vi → đối chiếu nguồn/loại trùng → ước lượng q và phân phối chi phí theo kịch bản → tính Q(p), p_min, K → lưu quyết định và biện pháp giảm thiểu → thu kết quả sự kiện, giá chốt, chi phí → cập nhật q và kiểm định chất lượng dự báo.

Schema tối thiểu gồm `market_event`, `event_observation`, `scenario_cost`, `quote_decision`, `quote_outcome`. Khóa `event_id`/`quote_id`/phiên bản và các trường `occurred_at`, `available_at`, `expires_at` giúp truy ngược thông tin thực sự có tại thời điểm quyết định. Không gán kết quả của một biện pháp giảm thiểu cho kịch bản không có biện pháp đó.

Nguồn phương pháp: [NIST — Bayesian reliability và Beta/Binomial](https://www.itl.nist.gov/div898/handbook/apr/section1/apr1a.htm); [Forecasting: Principles and Practice — kết hợp nhận định chuyên gia và dự báo thống kê](https://otexts.com/fpp3/judgmental.html). Phần cập nhật qua snapshot và kiểm tra margin chạy trong src/market_quality.py. Kho sự kiện dùng chung và luồng ký duyệt là phần đề xuất.
