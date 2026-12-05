# Đánh giá lại giải pháp v1 của Spotter AI

**Giữ mô hình hybrid làm chuẩn so sánh. Ưu tiên sửa cách lấy dữ liệu thị trường, bổ sung Data Quality Gate và kiểm định theo đúng luồng báo giá trước khi đưa model lên API.** Khi cần phục vụ báo giá online, triển khai Model Service độc lập, tách Dashboard và giữ bộ quy tắc thị trường trong backend báo giá ở giai đoạn đầu. Mạng nơ-ron hiện chỉ nên là phương án thử nghiệm.

Bản kiểm định `87debaa` bổ sung kết quả về độ phủ cho thành phố mới, so sánh Ridge với hybrid và thử enrichment index trên giá đăng. [Đọc phản biện và quyết định cập nhật](Spotter_AI_Review_87debaa.md)

## V1 làm tốt gì và bằng chứng còn thiếu ở đâu

V1 loại `quote_signal` khỏi mô hình mặc định, sửa một số lỗi dữ liệu, dùng validation theo thời gian và kiểm tra riêng các thành phố bị giữ lại khỏi tập huấn luyện. Trên bốn cửa sổ của tập development, hybrid đạt RMSE trung bình **43,15 USD** so với **45,20 USD** của Structural Ridge + TPS + Lane EB, giảm 4,5%. Trên nhóm thành phố được giữ lại, RMSE giảm 6,1%, từ **60,24 USD** xuống **56,56 USD**. Mô hình Ridge đơn giản hơn là một đối chứng mạnh khi đánh giá giá trị của phần residual GBDT. [Kết quả v1](validation_metrics.json)

Đề bài yêu cầu dự báo đủ 12.000 chuyến. Mình chạy lại `score.py`, xác nhận 12.000 dòng dự báo và 31 điểm cho biểu đồ tháng 12 vượt qua kiểm tra định dạng và giá trị đầu ra. CSV tháng 11–12 có 1.447 chuyến đi qua ít nhất một thành phố chưa thấy và không có `posted_rate`. Các số đo sai số dưới đây đến từ tập development có nhãn. Biểu đồ tháng 12 cho thấy hành vi dự báo trên một tuyến cố định. [Đề assessment](../Freight_Rate_ML_Assessment.pdf) · [Scorer](../score.py#L136-L159) · [Dữ liệu validation](../data/validation.csv)

### Kết quả kiểm tra lại theo cách phục vụ báo giá

Mình huấn luyện lại hybrid v1 trên 38.477 chuyến đến hết tháng 8/2025. Các chế độ dưới đây cùng được chấm trên 9.379 trong số 9.523 chuyến tháng 9–10, áp dụng bộ lọc RPM của v1. Sai số tính theo USD/chuyến. Bias là trung bình của dự báo trừ nhãn.

| Dữ liệu nhìn thấy lúc dự báo | RMSE | MAE | Bias |
| --- | ---: | ---: | ---: |
| Toàn bộ batch, có `market_index` từ CSV | 41,46 | 28,60 | −4,24 |
| Mô phỏng chấm từng chuyến, dùng giá trị index của chuyến nếu có | 55,56 | 38,59 | −27,25 |
| Bỏ toàn bộ cột index lúc dự báo, dùng `MarketIndexForecaster` của v1 | 91,94 | 65,84 | −61,43 |
| Huấn luyện lại hybrid và chấm với `market_index=1.0` ở cả hai phía | 180,01 | 134,48 | −133,69 |

Hai dòng giữa dùng cùng artifact vừa fit với dòng đầu. Chế độ chấm từng chuyến dùng các nhóm tối đa bốn dòng cùng ngày để đi đúng nhánh fallback của request một dòng. V1 lấy `mi_daily` từ trung bình của batch khi có ít nhất năm giá trị hợp lệ cùng ngày. `mi_daily` đi vào mô hình kể cả khi bản thân chuyến đã có index. Với artifact lưu trong repo, `TE-000002` được dự báo **5.229,30 USD** trong batch và **5.226,25 USD** khi chạy riêng. Bộ lọc Dashboard, cách chia batch và số chuyến gửi cùng request vì vậy có thể ảnh hưởng giá. Dòng cuối là thử nghiệm vô hiệu hóa index bằng hằng số, cho thấy phương án đó cần bị loại khỏi danh sách fallback cho v1. [Xử lý market index](../src/features.py#L137-L153) · [Tập kiểm tra theo thời gian](../train.py#L25-L44)

**Cố định snapshot thị trường theo nguồn, phạm vi và thời điểm phát hành.** Chốt `as_of` làm thời điểm ra quyết định và định nghĩa rõ mốc ngày dự báo của chuyến. Với index quan sát, backtest chỉ dùng dữ liệu đã được phát hành và hệ thống đã nhận trước hoặc tại `as_of`. Với index dự báo, có thể dùng giá trị cho một ngày tương lai nếu bản dự báo đã có tại `as_of`. CSV hiện có ngày ở cấp chuyến, nên cần kiểm tra lại khả năng phục vụ thật bằng dữ liệu có lịch sử phát hành. [Xử lý ngày và index trong v1](../src/features.py#L110-L153) · [Tài liệu Feast về point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins)

## 1. Data Quality Gate, metadata và enrichment

[Xem kết quả Gate và metadata trên dashboard](Spotter_AI_Pricing_Dashboard.html#pipeline) · [Mở sơ đồ luồng ML](Spotter_AI_ML_Pipeline.html)

V1 đã có làm sạch trong preprocessing. Gate nên đứng **trước** preprocessing để biến lỗi, sửa lỗi và thiếu nguồn thành các quyết định có thể truy vết. Mình thử trực tiếp với artifact v1. `distance=0` có thể trả `0 USD`, một giá trị `equipment` lạ cho cùng kết quả với Dry Van, còn thành phố lạ thiếu tọa độ có thể trả `NaN`. Đây là các ca nên thành kiểm thử đầu vào. [Mã xử lý tọa độ và equipment](../src/features.py#L110-L135) · [Feature khoảng cách và equipment](../src/features.py#L155-L201)

| Tình huống | Xử lý đề xuất |
| --- | --- |
| Thiếu trường bắt buộc, sai schema/đơn vị, khoảng cách ≤ 0, mã xe ngoài danh mục | Từ chối dòng và trả lý do có cấu trúc. Khi huấn luyện, cách ly dòng và giữ bản gốc để rà soát. Kiểm tra `load_id` trùng trong batch và chặn giá đầu ra không hữu hạn hoặc ≤ 0. |
| Lỗi có quy tắc sửa đáng tin cậy | Chuẩn hóa đơn vị. Chỉ dùng `abs(weight)` với nguồn đã xác nhận lỗi đảo dấu. Lưu giá trị gốc, quy tắc sửa và cờ đã sửa. |
| Thiếu giá trị tùy chọn, index quá hạn, thành phố mới thiếu tọa độ | Thử nguồn phụ đã duyệt trong thời gian cho phép. Nếu vẫn thiếu, dùng biến thể đã kiểm định cho đúng tình trạng dữ liệu hoặc chuyển báo giá sang người xử lý. City mới có tọa độ hợp lệ vẫn là ca cần hỗ trợ và đo riêng. |
| RPM cực trị hoặc phân phối đổi đột ngột | Cảnh báo theo nguồn, tuyến và loại xe. Giữ spike hợp lệ để mô hình học thị trường căng. Với nhãn nghi lỗi, tìm bằng chứng độc lập hoặc đối soát nguồn trước khi loại hàng loạt. |
| `quote_signal` đổi ý nghĩa hoặc thời điểm xuất hiện | Mặc định tắt. Chỉ xem xét bật lại khi biết cách tạo, thời điểm có giá trị và chứng minh được đóng góp trên nhiều cửa sổ thời gian. |

**Metadata tối thiểu.** Theo chuyến và nguồn, lưu `request_id` hoặc `load_id`, `as_of`, `source`, `event_at`, `available_at`, đơn vị, phiên bản schema, kết quả gate và lý do, giá trị trước/sau sửa khi có. Theo lần dự báo, lưu ID snapshot dữ liệu, phiên bản feature/model/policy, chế độ phục vụ, nguồn index và trạng thái fallback. Mỗi lần train cần manifest ghi snapshot dữ liệu, cutoff, mã nguồn, số dòng theo hành động và metrics theo nhóm để dựng lại kết quả.

### Luồng đã chạy trên dashboard replay

1. **Ingest và kiểm tra đầu vào.** Lưu định danh file nguồn và SHA-256. Thiếu cột bắt buộc dừng lượt chạy ở schema gate. Từng dòng sai định danh, ngày, khoảng cách, loại xe hoặc tọa độ có mã lỗi và vị trí trong file nguồn. Các dòng đó đi vào quarantine. Gate loại `quote_signal` khỏi dữ liệu chuyển xuống model.
2. **Kiểm tra nhãn và sửa dữ liệu.** Điều kiện nhãn và điều kiện đầu vào được ghi riêng. Với nguồn assessment, weight âm được sửa dấu trong feature processor và weight thiếu được điền trung vị train. Nhãn giá không hợp lệ hoặc ngoài dải RPM bị loại khỏi tập điểm và giá tham chiếu. Train cũng áp dụng quy tắc RPM và MAD của v1. Trên 48.000 dòng, có **677** nhãn nghi lỗi theo RPM, **292** weight âm, **300** weight cần điền và **374** market index gốc thiếu. Trong cửa sổ train đến hết tháng 6, bước RPM và MAD giữ lại **28.405/28.806** dòng. [Gate đã chạy](../src/data_quality.py) · [Luồng dựng replay](../src/generate_pricing_dashboard.py)
3. **Đóng snapshot và lưu metadata.** Replay dựng index D−1 và ghi `load_id`, `as_of_date`, `source_event_date`, `snapshot_version`, phiên bản schema/gate/feature/model, cutoff train và hiệu chỉnh, các giá trị weight trước/sau và mã hành động. `source_available_at` để trống vì CSV chỉ có ngày. Biên dữ liệu lịch sử vì thế dựa trên giả định replay theo ngày. Trong production, `available_at` phải có trước hoặc tại `as_of` khi dựng snapshot. Dashboard cho mở JSON metadata theo từng chuyến.
4. **Đối chiếu nhãn đã về.** Dashboard tính `100 × (1 − WAPE)` trên hai cửa sổ 7 ngày, yêu cầu mỗi cửa sổ ít nhất 200 nhãn hợp lệ và độ phủ từ 95%. Mốc kiểm định thử nghiệm là **điểm >95%**. Khi dữ liệu chưa đủ, chờ thêm nhãn. Khi có sự cố nguồn, khôi phục nguồn rồi chấm lại. Khi cả hai cửa sổ đều ≤95% và nguồn hoạt động, mở chẩn đoán và thử enrichment theo nhóm sai số.

### Luồng enrichment sau khi chẩn đoán

| Nơi sai số tăng | Hành động | Tiêu chí quyết định |
| --- | --- | --- |
| Snapshot index thiếu hoặc quá hạn | Kiểm tra feed, `available_at` và phạm vi. Khôi phục snapshot hoặc chạy phương án thiếu nguồn đã kiểm định. Phát lại cùng chuyến để đo tác động. | Cùng model và cohort, so độ phủ snapshot, WAPE và bias trước/sau. Trong kịch bản mất index của dashboard, dùng lại snapshot nâng điểm từ **94,48%** lên **98,22%**. |
| Nhãn bị sửa muộn hoặc cách định nghĩa giá thay đổi | Đối soát giá đăng/giá chốt và tạo phiên bản nhãn mới. Dựng lại cửa sổ điểm sau khi nhãn ổn định. | Đồng nhất loại giá và đơn vị, xác nhận thời điểm nhãn có hiệu lực, đo độ phủ và số nhãn được sửa theo nhóm. |
| Nguồn và nhãn ổn, lỗi dồn ở tuyến mới | Thử geocoding và dữ liệu đường bộ cho các tuyến bị ảnh hưởng. | Đo độ phủ địa lý, lỗi theo thành phố mới và cải thiện MAE trên cùng tập holdout. |
| Nguồn và nhãn ổn, lỗi dồn khi thị trường thiếu xe | Thử chỉ báo cung/cầu theo vùng và loại xe có lịch sử phát hành. | Dùng dữ liệu biết được tại `as_of`. So MAE, bias và độ phủ ở giai đoạn thiếu xe và các vùng còn lại. |

Mỗi lần thử gắn `source_version`, `event_at`, `available_at`, `join_key`, schema/đơn vị và phiên bản snapshot của nguồn bổ sung. Dữ liệu mới đi qua gate trước khi tạo feature. So challenger và phiên bản đang phục vụ trên cùng các chuyến, cửa sổ và cutoff. Ghi chi phí và độ trễ phát hành của nguồn. Phát hành sau khi điểm tổng hợp vượt 95%, nhóm trọng yếu giữ chất lượng đã chốt, và chạy ngầm đạt mục tiêu độ phủ và độ trễ. Giữ ID phiên bản cũ để rollback. Dashboard hiện thực hiện gate và phát lại từ CSV. Các nguồn địa lý và cung/cầu mới là đề xuất enrichment cần có dữ liệu và kiểm định riêng.

**Phản biện.** Trong 9.523 chuyến tháng 9–10, bộ lọc dùng nhãn của v1 bỏ 144 dòng. RMSE của hybrid là 41,46 USD trên tập lọc và 628,27 USD trên tập gốc. Chênh lệch lớn khiến việc phân loại đúng lỗi nhãn và giá cực trị hợp lệ trở thành ưu tiên. Báo cáo cả tập gốc, tập đã đối soát nhãn và độ phủ báo giá trên tổng số yêu cầu đi qua hệ thống. Chốt luôn mục tiêu kinh doanh. Repo dự báo `posted_rate` theo chuyến. Nếu sản phẩm cần dự báo giá chốt hoặc chi phí mua tải, cần có nhãn và benchmark tương ứng. [Bộ lọc tập đánh giá](../train.py#L25-L27) · [Kết quả trên tập gốc và tập lọc](validation_metrics.json)

## 2. Bật/tắt điều kiện thị trường trước khi chạy model

Đặt các quyết định về nguồn và biến thể dự báo ở backend báo giá, trước lời gọi Model Service. Chính sách có phiên bản, thời điểm hiệu lực, người chịu trách nhiệm, lý do quyết định và khả năng rollback. Trạng thái vận hành có thể gồm `auto` áp dụng khi thỏa điều kiện chất lượng và độ mới, `off` ngừng dùng nguồn, và `shadow` ghi kết quả thử nghiệm ẩn với người dùng. Đọc một phiên bản policy và snapshot xuyên suốt mỗi request để có thể phát lại đúng kết quả.

| Điều kiện | Hành động trước inference |
| --- | --- |
| Có index quan sát hợp lệ tại `as_of` | Chọn biến thể đã train cho index quan sát và truyền snapshot đã cố định. Với ngày tương lai, dùng bản dự báo đúng kỳ hạn nếu model đã được kiểm định cho nguồn đó. |
| Index thiếu, cũ, hoặc nguồn đang `off` | Dùng biến thể thiếu nguồn đã được đánh giá cho cùng horizon. Nếu chưa có biến thể đạt chuẩn, trả trạng thái cần báo giá thủ công. |
| Cuối quý, thời tiết hoặc gián đoạn lớn | Các tín hiệu dự báo phải có sẵn tại `as_of` và có kiểm định theo lát cắt liên quan. Quy tắc kinh doanh có thể chuyển request sang review hoặc chặn báo giá ngoài vùng phục vụ. |

Mỗi artifact phải khai báo bộ feature và chế độ phục vụ mà nó hỗ trợ. Ví dụ, `use_eoq_and_trend` hiện điều khiển ma trận của Ridge, trong khi cây vẫn nhận `eoq_ramp`, `doy` và `month_prog`. Một công tắc runtime trên artifact đã fit có thể đổi cấu trúc đầu vào hoặc chỉ tắt một phần tín hiệu. Cần huấn luyện và kiểm định biến thể cùng hợp đồng feature cho từng chế độ. Kiểm thử việc bật/tắt từng nguồn với replay và theo dõi bias, tỷ lệ fallback, tỷ lệ báo giá theo nhóm. [Feature Ridge](../src/features.py#L218-L245) · [Feature của cây](../src/model.py#L128-L171)

## 3. Tách Dashboard, bộ lọc và Model Service

| Thành phần | Trách nhiệm đề xuất |
| --- | --- |
| **Dashboard** | Lọc và trình bày chuyến, báo giá đã lưu, thời điểm dự báo và trạng thái thiếu nguồn. Việc lọc để hiển thị dùng dữ liệu đã chấm. Một thao tác yêu cầu báo giá mới gọi Quote API. |
| **Quote API và bộ quy tắc** | Kiểm tra điều kiện phục vụ, gọi Data Quality Gate, lấy snapshot, áp dụng policy, chọn biến thể hoặc trả trạng thái cần review. Giữ bộ quy tắc là module có kiểm thử riêng ở giai đoạn đầu. |
| **Model Service** | Service nội bộ nhận đầu vào đã chuẩn hóa và snapshot với schema có phiên bản. Nó tải artifact khi khởi động, thực hiện feature transform cùng phiên bản đã train, chạy inference và trả dự báo cùng phiên bản và trạng thái. Quote API lưu kết quả để phục vụ Dashboard và đối soát về sau. |
| **Training và enrichment offline** | Chuẩn hóa nguồn, dựng snapshot có thể phát lại, chạy backtest và đóng gói artifact. Nguồn dữ liệu chậm được cập nhật ngoài đường gọi báo giá. Model Service tiêu thụ artifact đã được phát hành. |

Tách Model Service khi đưa báo giá lên online giúp phát hành, tải lại và rollback model độc lập với Dashboard. Luồng batch và online nên dùng chung mã tính feature để cùng request, snapshot và model version cho cùng kết quả. Kiểm thử cache theo đầy đủ ngữ cảnh định giá, timeout, rollback, p95 latency và tỷ lệ lỗi. Chỉ tách bộ quy tắc thành service riêng khi nhiều hệ thống cần dùng chung policy hoặc có nhu cầu phát hành và vận hành độc lập đã được đo. Thêm một mạng gọi cho mỗi bước sẽ tăng số điểm có thể timeout và làm khó truy vết. Trong assessment, CLI vẫn cần xuất đúng 12.000 ID theo hợp đồng đề bài. [Entry point batch](../predict.py#L47-L94) · [Đề assessment](../Freight_Rate_ML_Assessment.pdf)

## 4. Có đáng chuyển sang mạng nơ-ron không?

**Chưa đáng chuyển.** Mình chạy một thử nghiệm thay riêng phần học residual của GBDT bằng MLP hai lớp ẩn `(64, 32)` có chuẩn hóa feature và target, seed 42. Hai mô hình hybrid dùng chung cấu trúc Ridge, TPS và Lane EB, cùng feature và cùng 31.176 dòng train tới hết tháng 8 sau khi giữ lại tám thành phố. Test tháng 9–10 có 9.379 dòng đã lọc RPM, trong đó 1.844 dòng có thành phố holdout. MLP dùng một cấu hình thăm dò và cả sáu lượt fit đều chạm giới hạn 100 vòng, nên kết quả đủ để xếp ưu tiên cho v1. Việc đánh giá các kiến trúc mạng khác cần một benchmark có tuning và nhiều cửa sổ.

| Mô hình | Có index từ CSV<br>RMSE toàn bộ / thành phố holdout | Bỏ cột index lúc chấm<br>RMSE toàn bộ / thành phố holdout |
| --- | ---: | ---: |
| Structural Ridge + TPS + Lane EB | 45,51 / 60,24 | 90,29 / 110,11 |
| Hybrid với residual HGB, seed 42 | 43,06 / 56,06 | 90,29 / 112,69 |
| Hybrid với residual MLP, seed 42 | 48,82 / 62,70 | 93,79 / 114,27 |

Để tái lập thử nghiệm, dùng nhóm tám thành phố trong `train.py`. Thay estimator ở tầng residual bằng `MLPRegressor`, dùng `StandardScaler` riêng cho đầu vào và target, Adam với `alpha=0.003`, `batch_size=256`, `max_iter=100`, `tol=0.0002` và `n_iter_no_change=8`. HGB và MLP đều dùng một seed cho lần fit cuối. [Holdout thành phố](../train.py#L76-L96) · [Tầng học residual](../src/model.py#L248-L273)

Mở lại hướng mạng nơ-ron khi dữ liệu bổ sung có cấu trúc đáng học, chẳng hạn chuỗi cung/cầu nhiều mùa, dữ liệu mạng tuyến đủ dày, hoặc khi phân tích residual tìm được tương tác mà hybrid bỏ sót. Ưu tiên thử MLP nhỏ hoặc ResNet cho dữ liệu bảng với geo feature liên tục để hỗ trợ city mới. So với Ridge + TPS + Lane EB, hybrid và một baseline cây được tuning trên cùng dữ liệu, cùng budget, cùng chế độ index. Các benchmark công bố trên dữ liệu bảng cũng cho thấy hiệu quả phụ thuộc bộ dữ liệu và giao thức đánh giá. [Grinsztajn và cộng sự](https://arxiv.org/abs/2207.08815) · [Gorishniy và cộng sự](https://arxiv.org/abs/2106.11959)

## 5. Phản biện thêm và thứ tự ưu tiên

- **Độ tin cậy của backtest.** Bốn cửa sổ v1 có tháng lặp giữa các fold. OOF bên trong hybrid dùng `KFold` xáo trộn, còn đầu vào train của tầng 2 được dựng từ OOF toàn cửa sổ. Cơ chế này có thể để nhãn của các dòng holdout nội bộ ảnh hưởng feature của dòng dùng để fit tầng 2. Dựng OOF theo cutoff thời gian, fit preprocessing và các tầng lồng nhau trong cutoff tương ứng, rồi đánh giá trên cửa sổ ngoài và nhiều nhóm thành phố chưa thấy. [Cửa sổ v1](../train.py#L150-L175) · [Cách dựng OOF](../src/model.py#L192-L209) · [Stacking v1](../src/model.py#L248-L289)
- **Xu hướng qua năm mới.** Với cùng tuyến tháng 12 và artifact trong repo, ngày 31/12/2025 cho **884,03 USD**, ngày 01/01/2026 cho **806,18 USD**. Kiểm tra riêng ảnh hưởng của thứ trong tuần, kết thúc quý và việc `doy / 365` quay về đầu chu kỳ. Nếu biến này mang nghĩa xu hướng dài hạn, dùng số ngày liên tục từ một mốc cố định và giữ các thành phần mùa vụ theo chu kỳ. [Thành phần lịch của v1](../src/features.py#L173-L181) · [Thành phần xu hướng của v1](../src/features.py#L221-L237)
- **Bằng chứng trong báo cáo.** Tương quan `quote_signal` với RPM đổi dấu rõ trên tập development. Hai tháng cuối trong biểu đồ dùng khoảng cách làm proxy, nên nhận định về hiệu quả đối với RPM tháng 11–12 cần nhãn thật. Báo cáo cũng nên ghi rõ 677 dòng bị lọc theo RPM và tổng 678 dòng bị loại sau cả pipeline, theo artifact kiểm tra được. [Mã tạo biểu đồ](../src/generate_report.py#L40-L74) · [Hai bước lọc nhãn](../src/model.py#L200-L210)

| Ưu tiên | Việc làm | Tiêu chí hoàn tất đề xuất |
| --- | --- | --- |
| **P0 · Khóa chất lượng và phép đo** | Chốt target và `as_of`, xây gate/metadata, snapshot index cố định và replay theo horizon. Tái lập các lát cắt batch, online, thiếu index, city mới và cuối quý. | Batch và online cho cùng giá với cùng đầu vào và snapshot. Có báo cáo về độ phủ, fallback, MAE/RMSE, bias và P95 lỗi tuyệt đối theo nhóm. Có test cho lỗi khoảng cách, loại xe lạ, thiếu tọa độ và nguồn về muộn. |
| **P1 · Phục vụ online** | Bọc model thành service, để policy có phiên bản trong Quote API, chạy ngầm trước khi dùng giá để báo khách. | Dashboard lọc dữ liệu mà giá đã chấm không đổi. Fallback đáp ứng ngưỡng sai số đã chốt hoặc chuyển review. Đo p95 latency, độ phủ báo giá và tỷ lệ fallback. Kiểm thử rollback theo từng phiên bản. |
| **P2 · Cải thiện có kiểm soát** | Enrichment theo lỗi đã xác định, sau đó so sánh challenger nếu còn dư địa. | Ví dụ ngưỡng thử nghiệm là MAE tổng thể giảm ít nhất 5% trên nhiều cửa sổ, MAE trên mỗi nhóm trọng yếu tăng tối đa 2%, và độ phủ cùng p95 latency đạt mục tiêu đã chốt. Chốt trước ngưỡng, số mẫu tối thiểu và các nhóm như city mới, thiếu index hoặc cuối quý. |

Các ngưỡng ra quyết định và cấu trúc service trong tài liệu là đề xuất cho bước tiếp theo. Các phép thử chạy cục bộ bằng Python 3.13 và scikit-learn 1.9.1 với CSV sẵn có. Chúng đo sai số trên tập development và hành vi của artifact, chưa đo chất lượng báo giá hoặc độ trễ trên tải production.

## 6. Dashboard giá báo Sales, markdown và truy vết

[Mở dashboard replay lịch sử](Spotter_AI_Pricing_Dashboard.html). Dashboard có 188 chuyến mẫu, theo dõi 47 ngày và chạy cục bộ. Mốc lịch sử lấy từ `posted_rate` trong `train_test.csv`, tính theo USD/chuyến. Đây là giá đăng trong bộ dữ liệu. Giá chốt, chi phí mua tải, báo giá từng khách hàng và chi tiết phụ phí chưa có trong CSV. Để áp dụng vào báo giá thật, cần chốt loại giá dùng làm chuẩn và lấy nhãn tương ứng từ hệ thống vận hành. [Schema dữ liệu development](../data/train_test.csv#L1) · [Mã dựng replay](../src/generate_pricing_dashboard.py)

| Chỉ số | Định nghĩa và cách đọc |
| --- | --- |
| **Giá cân bằng cho Sales** | Hiểu **49–51%** là phân vị **P49–P51** của giá dự báo theo điều kiện chuyến. Mặc định lấy P50. Replay nhân dự báo hybrid với phân vị 49%, 50% và 51% của tỷ lệ `posted_rate / predicted_rate`, hiệu chỉnh theo equipment trên tháng 7–8. Đây là cách hiệu chỉnh thực nghiệm cần đo lại độ chuẩn theo tuyến, horizon và chế độ nguồn trước khi áp dụng. |
| **Mốc giá ngày trước và tuần trước** | D−1 và D−7 là ngày lịch chính xác theo mặc định. Có thể gộp D−7 đến D−1 để tăng số mẫu. Giá mốc bằng trung vị `posted_rate / distance` của các chuyến qua bộ lọc, nhân với số mile của chuyến hiện tại. Hiển thị số mẫu, giá gốc và ID nguồn. Mốc trống khi bộ lọc loại hết ứng viên. |
| **Điểm sát giá 0–100%** | `100 × max(0, 1 − abs(giá đề xuất − giá mốc) / giá mốc)`. Tính riêng cho D−1 và D−7 khi kéo giá. |
| **Markdown có dấu** | `100 × (giá mốc − giá đề xuất) / giá mốc`. Số dương là mức giảm so với giá mốc và số âm là mức tăng. |
| **Điểm chất lượng mô hình** | `100 × max(0, 1 − WAPE)`, với `WAPE = tổng abs(dự báo − giá thực) / tổng giá thực`. Chỉ số này dùng dự báo đã ghi và nhãn đã về, độc lập với giá người dùng kéo trên Dashboard. Mục tiêu **>95%** tương đương **WAPE <5%** trên tập đủ điều kiện. Kèm MAE, bias và độ phủ nhãn để nhận biết sai lệch theo hướng và tình trạng thiếu nhãn. |

### Điều kiện chọn chuyến đối chiếu

| Bộ lọc | Cách áp dụng |
| --- | --- |
| **Nguồn và chất lượng** | Dùng `posted_rate` từ các dòng có `date` trước ngày định giá. Replay giả định giá của các dòng này đã có ở thời điểm đối chiếu. Chỉ nhận dòng có quãng đường dương và `1,30 < posted_rate / distance < 3,80`. Đây là ngưỡng sàng lọc của v1. Hiển thị số dòng bị loại trong toàn cửa sổ. |
| **Tuyến và loại xe** | Luôn cùng equipment và chiều vận chuyển. Mặc định hai đầu tuyến phải trùng. Người dùng có thể chọn mở rộng 75 hoặc 150 mi ở từng đầu, tính theo khoảng cách đường chim bay từ tọa độ trong CSV. Nếu mở rộng, kết quả ghi rõ có tuyến lân cận. |
| **Quãng đường và tải trọng** | Mặc định quãng đường lệch tối đa ±20%, có thể siết ±10% hoặc bỏ giới hạn. Tải trọng có thể lọc ±20% hoặc ±35% so với chuyến hiện tại. Khi bật, chỉ dùng tải trọng gốc dương của cả hai chuyến. |
| **Thị trường** | Có thể lọc snapshot index trong ±5% hoặc ±10% so với chuyến hiện tại. Cả hai index lấy từ trung bình ngày trước của từng chuyến. Bộ lọc yêu cầu có index ở cả hai phía. |
| **Cửa sổ và độ phủ** | So D−1 với D−7 hoặc với mốc gộp 7 ngày. Ở chế độ gộp, D−1 nằm trong cả hai mốc. Ngưỡng mẫu mặc định là 3 cho mỗi mốc, có thể chọn 5 hoặc 10. Hiện số mẫu qua lọc trên số ứng viên đã qua gate giá, loại xe và phạm vi tuyến. |

Điểm cân bằng P50 và hai cận P49/P51 đến từ snapshot của model. Các bộ lọc lịch sử chỉ thay mốc markdown, điểm sát giá và chất lượng tham chiếu. Giá thấp hơn P49 đổi `filter.condition` thành `below_p49` và chuyển sang duyệt giảm giá. Trên P51 đổi thành `above_p51` và chuyển sang duyệt giá cao. Trong dải là `balanced`. Prototype yêu cầu ít nhất một mốc đủ số mẫu và toàn bộ mẫu của mốc đó đúng hai đầu tuyến để cho phép báo giá. Mốc ít mẫu, thiếu dữ liệu hoặc chỉ đủ nhờ mở rộng tuyến chuyển sang duyệt tham chiếu. Production cần ghi giá trước/sau, cấu hình bộ lọc, ID các chuyến nguồn, mã điều kiện, người thao tác, lý do duyệt và phiên bản policy. [Định nghĩa phân vị của NIST](https://www.itl.nist.gov/div898/handbook/prc/section2/prc262.htm)

**Ví dụ từ replay.** Chuyến Flatbed Syracuse → Mobile ngày 25/10/2025 có P50 **2.415,80 USD** và dải **2.414,86–2.416,75 USD**. Với bộ lọc mặc định, mốc D−1 là **2.408,07 USD** và mốc D−7 là **2.445,91 USD** sau khi quy đổi cùng số mile. Ở P50, điểm sát giá lần lượt là **99,68%** và **98,77%**, còn markdown lần lượt là **−0,32%** và **+1,23%**. Mỗi mốc chỉ có một chuyến nên chuyển sang duyệt tham chiếu. Nếu chọn tải trọng ±20%, mốc D−1 trống vì chuyến đó nặng 19.245 lb, lệch 32,2% so với chuyến đang định giá nặng 28.384 lb. Replay dùng hybrid một seed fit đến 30/06/2025 và snapshot index trung bình ngày D−1, giả định dữ liệu D−1 đã về trước lúc định giá D. Dữ liệu repo chỉ xác nhận được ngày. [Mã dựng replay](../src/generate_pricing_dashboard.py)

### Luồng cảnh báo và điều tra drift

1. **Truy dấu từ báo giá.** Gắn mã chuyến, phiên bản policy, phiên bản model và hiệu chỉnh, nguồn index, snapshot ID, xử lý weight, hash dataset và ID các giá đối chiếu. Bảng drift trên Dashboard dẫn đến bước tương ứng. Trong production, gắn thêm thời điểm dữ liệu về, kết quả gate và ID dự báo/nhãn để tái lập được một báo giá.
2. **Tách sự cố nguồn khỏi suy giảm sai số.** Replay theo dõi tỷ lệ thiếu index ở nguồn và ở snapshot, tỷ lệ sửa/điền weight, quãng đường trung vị và tỷ lệ nhãn nghi lỗi RPM. Ngưỡng minh họa so với mốc tháng 7–8 là +2 điểm phần trăm cho thiếu index và nhãn nghi lỗi, +1,5 điểm phần trăm cho weight, và lệch ít nhất 20% cho trung vị quãng đường. Mất nguồn index ưu tiên cảnh báo vận hành, kiểm tra snapshot, khôi phục nguồn và chấm lại. Báo cáo chính thức cần tách theo vùng/tuyến, equipment, độ dài horizon và chế độ phục vụ để phát hiện nhóm yếu dù điểm chung còn cao.
3. **Mở retrain challenger khi có đủ bằng chứng.** Dùng hai cửa sổ 7 ngày không chồng lấn trước ngày đang xem. Mỗi cửa sổ cần ít nhất 200 nhãn đạt gate, với độ phủ từ 95%. Nếu cả hai có điểm **≤95%** và nguồn đang hoạt động, tạo cảnh báo đánh giá lại model. Trong production, xử lý sự cố dữ liệu đang mở trước, đánh giá challenger trên cửa sổ ngoài mẫu và chạy ngầm rồi mới cân nhắc chuyển model. Chỉ tăng ngưỡng kiểm soát hoặc chuyển review khi cần xử lý ngay chất lượng báo giá.

Ở ngày minh họa trên, điểm chất lượng 7 ngày đạt **98,22%** trên **1.054/1.075** nhãn. Chọn kịch bản mất nguồn cho **94,48%** và cảnh báo khôi phục nguồn. Chọn kịch bản tăng 10% dự báo cho **91,60%** và cảnh báo đánh giá retrain vì cả hai cửa sổ không đạt. Hai chế độ mô phỏng chỉ thay dữ liệu giám sát. Cập nhật dữ liệu replay bằng `python -m src.generate_pricing_dashboard` với môi trường đã cài requirements. HTML đọc tệp `pricing_dashboard_data.js` cùng thư mục.

## 7. Mạng nơ-ron có giúp rút ngắn retrain không?

**Có thể rút ngắn phần cập nhật residual, đồng thời giữ bước full retrain định kỳ.** `MLPRegressor.partial_fit` cho phép tiếp tục fit một lượt trên lô mới. Khi cấu trúc feature, Ridge nền, scaler và định nghĩa target còn tương thích, có thể cập nhật residual bằng nhãn mới và một mẫu dữ liệu cũ để duy trì chất lượng ở các tuyến ít gặp. Khi thay target, bộ feature, scaler hoặc Ridge nền, phải huấn luyện lại residual tương ứng và kiểm định toàn pipeline. [API `partial_fit` của scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html#sklearn.neural_network.MLPRegressor.partial_fit)

Mình thử giữ Ridge + TPS + Lane EB ở cutoff tháng 6, fit MLP `(32, 16)` trên residual log-rate tháng 7 trong 20 lượt, rồi cập nhật 10 lượt bằng dữ liệu tháng 8 và 25% mẫu tháng 7. So với MLP khởi tạo lại cho 30 lượt trên gộp tháng 7–8, cùng scaler fit tháng 7. Tất cả được đánh giá trên các chuyến đã lọc RPM tháng 9–10 với index trong CSV. Thời gian cục bộ đo riêng `.fit` hoặc phần cập nhật estimator, với hai luồng tính toán. Thời gian này chưa gồm xử lý nguồn, dựng feature, backtest, chạy ngầm hoặc phát hành artifact.

| Phương án | Thời gian fit/cập nhật | RMSE (USD/chuyến) |
| --- | ---: | ---: |
| Hybrid HGB một seed, fit đến hết tháng 8 | 4,923 s | **41,70** |
| Ridge + TPS + Lane EB, fit đến hết tháng 8 | 0,163 s | 42,85 |
| Ridge giữ cố định + cập nhật MLP residual tháng 8 | 0,044 s | 43,39 |
| Ridge giữ cố định + fit lại MLP residual tháng 7–8 | 0,204 s | 44,19 |

**Kết luận.** Incremental MLP giảm thời gian cập nhật residual khoảng **4,6 lần** trong phép thử nhỏ. Hybrid HGB vẫn đạt RMSE thấp nhất, còn Ridge fit đầy đủ nhanh và có RMSE tốt hơn MLP cập nhật ở cửa sổ này. Ưu tiên tối ưu chu trình hiện tại bằng cache snapshot và ma trận feature theo cutoff, tăng tốc đối chứng Ridge khi cần, rồi chạy full hybrid theo lịch hoặc theo cảnh báo đã xác minh. Mạng nơ-ron đáng thử nếu chu trình cập nhật dày hơn, có đủ nhãn mới và cần học thêm embedding tuyến, chuỗi cung/cầu hoặc nhiều phân vị cùng lúc. Chỉ đưa incremental residual vào vận hành sau khi chứng minh lợi ích về thời gian từ nhãn đến artifact đạt chuẩn và giữ được chất lượng theo nhóm qua nhiều đợt cập nhật.
