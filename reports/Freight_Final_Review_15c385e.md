# Đánh giá bản final: độ chính xác, tính từ lịch sử và nợ kỹ thuật

Đối tượng: nhánh `baseline-f913a36`, commit `15c385e` (`finalize`). Ngày đánh giá: 06/12/2026. Cây làm việc sạch khi bắt đầu. Kiểm chứng từ `git archive`, dùng môi trường `.venv` hiện có; không cài lại môi trường mới. Không sửa model, dữ liệu hay báo cáo final đã commit. Các file trong thư mục bằng chứng là phần bổ sung của lần đánh giá này.

## 1. Kết luận

**Nhận định “model final chưa đạt >95%” không khớp kết quả chạy lại nếu 95% là score WAPE hoặc tỷ lệ chuyến sai số không quá 5%.** Model đạt cả hai chỉ tiêu ở cả bốn kỳ, kể cả khi chấm toàn bộ nhãn gốc. Tuy nhiên, nó chưa đạt điều kiện mọi chuyến đều lệch không quá 5%. Đó là ba tiêu chí khác nhau, cần ghi thành hợp đồng nghiệm thu ngay từ đầu.

**Yêu cầu đơn giản hóa có cơ sở.** Bảng tra lịch sử đạt score 96,33% trên tập tháng 9–10 sau lọc nhãn. Bản final cũng đã bỏ HGB khỏi cấu hình mặc định, dùng hồi quy log Ridge cùng hiệu chỉnh tuyến và nội suy địa lý. Không có bằng chứng từ lần kiểm tra này để đổi sang mạng nơ-ron hay thêm microservice nhằm đạt ngưỡng 95%.

**Nợ kỹ thuật vẫn có lỗi đáng chặn phát hành tự động.** Đặc biệt, CLI kiểm tra hash một artifact nhưng có thể nạp artifact khác: thử nghiệm thay model làm giá gấp đôi vẫn hoàn tất và báo hash của model cũ. Các test hiện có vẫn 7/7 PASS. Vì vậy, “production-grade” trong README mạnh hơn bằng chứng bảo vệ thực tế.

## 2. Định nghĩa toán học của 95%

Với giá ghi nhận \(y_i>0\), giá dự báo \(\hat y_i\), sai số tương đối \(e_i=|\hat y_i-y_i|/y_i\):

\[
S_{WAPE}=100\left(1-\frac{\sum_i|\hat y_i-y_i|}{\sum_i y_i}\right).
\]

\(S_{WAPE}>95\) chỉ yêu cầu tổng sai số tuyệt đối dưới 5% tổng giá trị. Các chuyến giá cao có trọng số lớn hơn. Đây không phải xác suất dự báo đúng.

\[
A_{5\%}=\frac{100}{N}\sum_i\mathbf1(e_i\le0.05).
\]

\(A_{5\%}>95\) yêu cầu hơn 95% chuyến nằm trong dung sai ±5%, vẫn cho phép một số chuyến vượt dung sai.

Nếu “tuyệt đối” nghĩa là **mọi chuyến** đều nằm trong dung sai thì phải kiểm tra:

\[
\max_i e_i\le0.05.
\]

Tháng 9–10 sau lọc nhãn: model có \(A_{5\%}=99.7761\%\), còn **21/9.379 chuyến** vượt 5%, và sai số tương đối lớn nhất **7,635%**. Vậy đạt hai chỉ tiêu đầu, chưa đạt chỉ tiêu thứ ba. Các con số này là kết quả hồi kiểm; chưa phải bảo đảm cho mọi giao dịch tương lai.

“Dải dự báo 90%”, “độ tin cậy thống kê 95%”, “P49–P51” và ba tiêu chí trên cũng không đồng nghĩa. P49–P51 là dải phân vị rất hẹp quanh trung vị, không phải bằng chứng rằng giá chính xác 98–100%.

## 3. Kết quả chạy lại trên cùng dòng dữ liệu

Thí nghiệm dùng model cố định tại ngày cắt; không thêm nhãn của kỳ chấm vào lịch sử. Bảng tra lấy trung vị log(giá/dặm) theo `equipment × pickup × delivery`, thiếu nhóm thì lùi về `equipment × pickup`, rồi `equipment`, cuối cùng toàn cục. Đây là baseline đã có trong thang so sánh, không phải tuyên bố rằng mọi thuật toán tính lịch sử đều có chất lượng như vậy.

### Nhãn qua quy tắc lọc

| Train đến | Kỳ chấm | N | Bảng tra: score | Bảng tra: trong ±5% | Model final: score | Model final: trong ±5% |
|---|---|---:|---:|---:|---:|---:|
| 30/04 | 05–06 | 9.571 | 93,802% | 41,500% | 98,436% | 99,018% |
| 30/06 | 07–08 | 9.538 | 95,772% | 66,943% | 98,782% | 99,885% |
| 31/07 | 08–09 | 9.297 | 96,147% | 71,797% | 98,796% | 99,806% |
| 31/08 | 09–10 | 9.379 | 96,328% | 73,302% | 98,784% | 99,776% |

Ở kỳ 09–10, MAE bảng tra **86,66 USD/chuyến**, model **28,70 USD/chuyến**. Model giải thích thêm biến động giữa các chuyến mà trung vị nhóm chưa xử lý. Muốn đơn giản hóa tiếp, cần so thêm từng hiệu chỉnh với bảng tra trên cùng mẫu; không thể kết luận tất cả thành phần hiện tại đều cần thiết từ bảng này.

### Toàn bộ nhãn gốc, không loại các dòng bị nghi ngờ

| Kỳ chấm | N | Bảng tra: score | Model final: score | Model final: trong ±5% |
|---|---:|---:|---:|---:|
| 05–06 | 9.696 | 91,742% | 96,268% | 97,741% |
| 07–08 | 9.671 | 93,671% | 96,597% | 98,511% |
| 08–09 | 9.429 | 94,083% | 96,665% | 98,409% |
| 09–10 | 9.523 | 94,058% | 96,453% | 98,267% |

Vì vậy kết luận “đạt 95%” của model không chỉ do bỏ nhãn khó. Tuy nhiên, chênh lệch giữa hai bảng đủ lớn để bắt buộc hiển thị cả hai. “Nhãn nghi ngờ” là kết quả quy tắc, chưa phải xác minh độc lập rằng giá giao dịch sai.

Các kỳ có chồng tháng; không được cộng chúng thành số quan sát độc lập. Các cửa sổ này cũng đã được dùng nhiều lần trong quá trình phát triển. Đây là tái lập benchmark phát triển, không phải tập nghiệm thu mới chưa từng được xem. `validation.csv` tháng 11–12 không chứa `posted_rate`; chưa có căn cứ tính accuracy tháng 11–12 từ file này. `score.py` chạy qua không thay thế phép chấm với nhãn thật.

## 4. Vì sao 10 tháng và bộ lọc giới hạn chưa đồng nghĩa đủ mẫu so sánh

Toàn bộ dữ liệu có **48.000 dòng**. Sau quy tắc RPM của dashboard còn **47.323 dòng**, chia thành **10.763 nhóm tuyến có hướng × loại xe**, trung vị **3 dòng/nhóm trong cả 10 tháng**. Đây là số mẫu trong từng nhóm, khác với tổng số tháng hoặc tổng số dòng.

Đo lại trên tất cả **9.523 yêu cầu tháng 9–10**, với bộ lọc mặc định của dashboard: đúng hai đầu tuyến, cùng loại xe, quãng đường ±20%, không hạn chế tải trọng/chỉ số thị trường. Chỉ dùng ngày trước ngày báo giá; cửa sổ 30 ngày dưới đây là trượt, không phải tháng lịch liền trước.

| Cửa sổ tham chiếu | Không có mẫu | Có ít nhất 3 mẫu |
|---|---:|---:|
| Đúng ngày trước D−1 | 98,047% | 0,000% |
| Đúng ngày tuần trước D−7 | 98,183% | 0,011% |
| 7 ngày trước | 87,304% | 0,105% |
| 30 ngày trước | 58,280% | 3,854% |

Siết thêm điều kiện trên cùng cửa sổ chỉ có thể giữ nguyên hoặc giảm số mẫu. Nới bán kính địa lý có thể tăng mẫu nhưng thay đổi khái niệm “chuyến tương đương”, cần kiểm chứng riêng.

Với yêu cầu \(x\), thời điểm \(t\), lịch sử dài \(W\), tập tham chiếu hợp lệ có dạng:

\[
H(x,t)=\{j:t-W\le t_j<t,\;a_j\le t,\;F(x_j,x)=1,\;G_j=1\},
\]

trong đó \(a_j\) là thời điểm dữ liệu thực sự có sẵn, \(F\) là bộ lọc đầu vào, \(G\) là trạng thái chất lượng. CSV hiện có ngày sự kiện, chưa có timestamp chứng minh \(a_j\); replay D−1 vì vậy vẫn chứa giả định về độ trễ nguồn.

Giá tham chiếu đơn giản:

\[
R(x,t)=d_x\operatorname{median}_{j\in H(x,t)}\left(\frac{y_j}{d_j}\right).
\]

Phép tính này có thể tái lập chính xác. Nó chưa chứng minh \(R=y_{\text{giao dịch tiếp theo}}\), vì đã giả định phép chuẩn hóa theo dặm và các điều kiện lọc làm các chuyến đủ tương đương. Với \(H=\varnothing\), không được tự tạo một “giá thật lịch sử”.

Nếu \(z_j=d_xy_j/d_j\), độ lệch chuẩn mẫu là:

\[
s=\sqrt{\frac{1}{n-1}\sum_{j\in H}(z_j-\bar z)^2},\quad n\ge2.
\]

Đây là độ phân tán các chuyến lịch sử đã quy đổi, không tự động là sai số dự báo hoặc một khoảng đảm bảo 95%. Với mẫu quá ít, dashboard phải thể hiện thiếu bằng chứng thay vì chỉ tô màu xanh.

Một khác biệt triển khai cần sửa rõ trong yêu cầu: bộ lọc dashboard hiện tại thay đổi **mẫu tham chiếu**; sự kiện `reference-filters/change` gọi `refreshReferences()` và `renderPrice()`, không chạy lại model. Giá P50 đã được tính trước. Do đó chưa thể diễn giải dashboard này là “model được chạy sau khi áp bộ lọc đang chọn”.

## 5. Lỗi triển khai đã tái hiện và điều kiện khắc phục

P1 dưới đây nghĩa là phải xử lý trước khi coi luồng là sẵn sàng tự động báo giá. Đây là phát hiện, **chưa được sửa trong code final bởi lần đánh giá này**.

| Ưu tiên | Phát hiện / bằng chứng | Hậu quả | Điều kiện hoàn tất |
|---|---|---|---|
| P1 | `predict.py:36` kiểm tra artifact ghi trong manifest, nhưng dòng 42 nạp `args.model` độc lập. Thử artifact khác với hệ số giá ×2: CLI exit 0, giá trung vị ×2, summary vẫn báo hash artifact ban đầu. | Đầu ra không được ràng buộc với đúng model đã xác minh. | Hàm load phải xác minh hash của chính đường dẫn được nạp; test đổi model phải bị từ chối trước dự báo. |
| P1 | `src/manifest_utils.py:103`: `check_data=True` chỉ so hash nếu file tồn tại. Manifest trỏ tới file không tồn tại vẫn PASS. `--train-data` ở CLI cũng độc lập với đường dẫn trong manifest. | Tuyên bố nguồn dữ liệu đã xác minh không luôn đúng; lịch sử dùng guardrail có thể khác nguồn đã kiểm tra. | Quy định rõ khi nào cần dữ liệu; khi bắt buộc thì thiếu/mismatch phải fail; ràng buộc đúng file được sử dụng. |
| P1 | `src/model.py:325` chỉ gọi gate đầu vào, không kiểm tra horizon. Ngày 01/01/2027 được trả giá **920,77 USD**, status `OK`. | Gọi model trực tiếp bỏ qua giới hạn chỉ được kiểm tra ở CLI. | Một entry point phục vụ có kiểm tra horizon bắt buộc; phép dự báo nội bộ cho backtest phải được tách rõ. |
| P1 | `src/contracts.py:63` kiểm tra tồn tại cột, chưa kiểm tra tên địa điểm rỗng/null. Cả hai ca pickup rỗng/null đều trả **854,36 USD**, status `OK`. | Thiếu định danh bị diễn giải như thành phố mới hợp lệ khi tọa độ vẫn có. | Gate định danh thống nhất; nếu có hỗ trợ định giá chỉ từ tọa độ thì phải là chế độ rõ ràng, không status OK im lặng. |
| P1 | `src/data_quality.py` chấp nhận tọa độ (0,0), quãng đường 6.000 mi, tải trọng 500.000 lb; `src/contracts.py` từ chối cả ba. Generator sau đó kiểm tra model và có thể dừng vì dòng replay được coi là eligible nhưng bị serving từ chối. | KPI “được chấp nhận” ở dashboard khác serving; cùng dữ liệu cho kết quả gate khác nhau. | Một hợp đồng đầu vào chung, policy nhãn riêng; test parity trên cùng bộ dữ liệu lỗi. |
| P1 | Bộ lọc UI chỉ thay tập tham chiếu; không được truyền vào phép tính giá model. | Chưa đáp ứng cách hiểu “bật/tắt điều kiện trước khi chạy model”. | Chốt ngữ nghĩa filter; trả kèm phiên bản filter, số mẫu trước/sau, phương pháp giá và fallback của chính yêu cầu đó. |
| P2 | `train.py:77` tự fit lại quy tắc lọc nhãn trên cả kỳ chấm. Đây là chọn mẫu dựa vào target chưa có khi ra giá. | Không được coi “nhãn eligible” là bộ lọc đầu vào có thể dùng để đảm bảo trước khi báo giá. | Báo raw + label-selected; đóng băng tiêu chí kiểm toán nhãn hoặc có trạng thái xác minh độc lập; ghi riêng coverage theo input. |
| P2 | Envelope trong `src/decision.py:139` dùng min/max RPM theo equipment × bucket distance của toàn lịch sử, không theo bộ lọc tuyến UI hoặc độ mới. | `OK: 12000` chỉ nói qua envelope rộng, không chứng minh 12.000 chuyến có mẫu đối chiếu sát. | Báo đúng định nghĩa và số mẫu; kiểm tra tập tham chiếu dùng thật, độ mới, tuyến và sparse fallback. |
| P2 | `train.py` không có `--validate` vẫn ghi các phân vị conformal mặc định 0,032/0,048/0,045. | Artifact mới có thể mang dải “90%” mà chưa được hiệu chuẩn cho lần train đó. | Manifest phân biệt default/chưa hiệu chuẩn với calibrated, hoặc chặn xuất dải nếu thiếu bằng chứng. |

Không gọi những lỗi đã được sửa ở commit trước là lỗi hiện hành: `src/fstats.py` và lock file hiện có trong bản xuất sạch; train lại chạy được. Bộ test hiện có kiểm chứng được bảy bất biến hữu ích, nhưng không chứa các ca bypass vừa nêu.

## 6. Phương án thu gọn và tiêu chí nghiệm thu

Luồng tối thiểu nên là: **hợp đồng đầu vào → lịch sử có sẵn tại thời điểm báo giá → lọc mẫu → giá tham chiếu và độ phân tán → hiệu chỉnh hồi quy nếu đã chứng minh cần → quyết định cho phép báo/duyệt tay → lưu kết quả và nhãn trả về**. Có thể thực hiện trong một thư viện và một entry point phục vụ; chưa có phép đo tải hay yêu cầu triển khai độc lập để biện minh việc tách mọi bước thành microservice.

1. Nếu mục tiêu là tính thống kê lịch sử: nghiệm thu chính xác truy vấn, đơn vị, thời điểm, filter và phép tính; không gắn nhãn “accuracy dự báo” cho một phép tổng hợp.
2. Nếu mục tiêu là dự báo giá chuyến mới: dùng đồng thời `score WAPE`, `A5%`, bias, số yêu cầu và coverage. Giữ model hiện tại làm mốc trong khi kiểm chứng phương án đơn giản hơn; chưa có lý do chuyển sang MLP.
3. Nếu chỉ tự động báo cho nhóm đủ bằng chứng, đặt \(B_i=1\) khi hệ thống chấp nhận tự động. Báo cả:

\[
\text{Coverage}=\frac{\sum_iB_i}{N},\qquad
A_{5\%,auto}=\frac{\sum_iB_i\mathbf1(e_i\le0.05)}{\sum_iB_i}.
\]

Không được đạt accuracy cao bằng cách từ chối gần hết yêu cầu rồi giấu coverage. Ngưỡng số mẫu tối thiểu phải được kiểm chứng; “3 mẫu” đang là mặc định UI, chưa phải bằng chứng đủ tin cậy.

4. Khi có nhãn trả về, cảnh báo `A5% <90%` và `score <90` phải là hai điều kiện được đặt tên riêng; mẫu chưa có nhãn không thể có accuracy thực đo. Cảnh báo chất lượng/nguồn dữ liệu cần xử lý nguồn trước; drift mức giá cần so hiệu chỉnh mức trước khi quyết định retrain.
5. Muốn nghiệm thu mọi chuyến trong ±5%, phải khai báo đúng điều kiện `max APE ≤5%` trên tập nghiệm thu định trước và cơ chế chuyển duyệt cho vùng chưa được kiểm chứng. Không đổi tên WAPE thành bảo đảm từng chuyến.

Model mặc định hiện tại có dạng tính toán xác định:

\[
\hat y=\exp\{b+\boldsymbol\beta^T\phi(x,t)+u_{pickup}+v_{delivery}+\gamma_{lane}\}.
\]

\(\phi\) chứa đặc trưng khoảng cách, tải trọng, loại xe, thị trường và lịch; hiệu ứng địa điểm chưa thấy dùng nội suy, hiệu chỉnh tuyến có co theo dữ liệu. Vì vậy trọng tâm tiếp theo là kiểm soát dữ liệu, đo giá trị của từng thành phần và làm kín entry point, không phải coi bài toán này bắt buộc cần neural network.

## 7. Tái lập và giới hạn của bằng chứng

- `train.py --validate` chạy xong từ bản xuất commit: **60,3 giây** trong lần chạy này; fit model cuối **0,716 giây**. Không coi đây là benchmark latency production.
- Train lại rồi chạy `predict.py`: **12.000 dự báo và 31 dòng tháng 12 trùng từng byte** với file đã commit.
- `validation_metrics.json`: chỉ khác thời gian fit và hash artifact; các metric dự báo trùng.
- Artifact joblib khác hash sau retrain; điều này không làm mất kết quả trùng byte của dự báo, nhưng không được dùng hash artifact làm bằng chứng tái lập bit-for-bit.
- `tests/test_invariants.py`: **7/7 PASS**; `score.py`: exit 0.
- Bypass artifact ×2 chỉ thực hiện trên bản sao tạm; không ghi đè model hoặc submission của workspace.
- Lần đánh giá này không triển khai sửa lỗi, không claim đã đạt SLA tương lai, không kiểm tra thủ công tất cả trang PDF. Bảng số được đối chiếu với JSON nguồn báo cáo và chạy lại code.

Lệnh tái lập, từ thư mục repo (đường dẫn snapshot phải là thư mục mới):

```bash
mkdir -p /tmp/freight-final-review-snapshot
git archive 15c385e | tar -x -C /tmp/freight-final-review-snapshot
# Dùng đường dẫn tuyệt đối tới Python của môi trường đã cài requirements.lock.
# Trong snapshot, chạy train.py --validate rồi predict.py bằng Python đó.
.venv/bin/python -I reports/review_15c385e_evidence/a01_verify.py /tmp/freight-final-review-snapshot reports/review_15c385e_evidence
.venv/bin/python -I reports/review_15c385e_evidence/a02_support.py /tmp/freight-final-review-snapshot reports/review_15c385e_evidence
.venv/bin/python -I reports/review_15c385e_evidence/a03_reproduce.py . /tmp/freight-final-review-snapshot reports/review_15c385e_evidence
```

Bằng chứng chính: [kết quả model và ca lỗi](review_15c385e_evidence/a01_results.json), [số mẫu theo filter](review_15c385e_evidence/a02_results.json), [tái lập và bypass manifest](review_15c385e_evidence/a03_results.json). CSV nén cạnh các script giữ dự báo theo dòng và số mẫu tham chiếu để truy ngược.
