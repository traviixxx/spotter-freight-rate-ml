# So sánh giải pháp: nhánh `baseline-f913a36` và nhánh `main`

**Phạm vi.** Hai nhánh cùng tách ra từ `f913a36`:

| Nhánh | Commit đầu | Giải pháp dự báo |
|---|---|---|
| `main` | `7e6d9c6` (local, đi trước `origin/main` 1 commit) | Model gốc của `f913a36`: hybrid Ridge + TPS + HGB residual + Lane EB. Các commit sau chỉ thêm review, gate dữ liệu cho replay, dashboard và thí nghiệm MLP; `src/model.py`, `src/features.py`, `train.py`, `predict.py` và `validation_predictions.csv` không đổi so với `f913a36` |
| `baseline-f913a36` | `7752f48` "refactor_skills" | Viết lại theo bộ skill `forecast-*`: Ridge chuẩn hoá + TPS + Lane EB (k ước lượng từ dữ liệu), EIV khi train, bỏ HGB; thêm hợp đồng đầu vào, lớp quyết định, manifest, 7 test bất biến |

**Cách kiểm chứng.**
1. Tái lập nhánh refactor từ `git archive 7752f48` bằng đúng lệnh README.
2. Chạy cả hai model trong tiến trình riêng, trên **cùng** 4 fold thời gian, **cùng** 37,785 dòng test (dải RPM 1.30–3.80) và cùng holdout 8 thành phố. Mỗi model tự lọc nhãn train theo quy tắc của nó.
3. Chạy cùng một bộ kiểm tra phục vụ (đầu vào lỗi, batch, ranh giới năm, horizon) lên artifact đã commit của mỗi nhánh.
4. So 12,000 dự báo validation và biểu đồ tháng 12.

Script và log: [compare_baseline_vs_main_evidence/](compare_baseline_vs_main_evidence/). Khoảng tin cậy là bootstrap ghép cặp theo ngày, 2,000 lần, một trọng số cho mỗi ngày ở mọi fold chứa ngày đó.

**Giới hạn.** Dữ liệu tổng hợp; tháng 11–12 không có nhãn, nên mọi so sánh chất lượng đo trên tháng 5–10. Model gốc có HGB nên phụ thuộc seed; tôi dùng cấu hình đã commit.

---

## 1. Kết luận

**Nhánh `baseline-f913a36` là ứng viên production tốt hơn, nhưng chưa sẵn sàng merge, và báo cáo của nó nói quá ở hai chỗ.**

- **Độ chính xác ngang nhau ở chế độ liên quan.** Với từ 6 tháng train trở lên (F2–F4), chênh MAE là −$0.01 [−0.15, +0.12]. Thành phố mới: −$0.52 [−1.37, +0.34]. Trên 12,000 chuyến validation, hai bộ dự báo gần như trùng: tương quan 0.99998, chênh trung vị 0.22%, tổng sổ giá +0.05%.
- **Kém hơn khi lịch sử ngắn.** Ở F1 (4 tháng train), bản refactor kém rõ: MAE +$4.42 [3.52, 5.39], RMSE +$12.26 [8.61, 16.18], tỷ lệ lệch ≤5% là 99.02% so với 99.79%. Gộp 4 fold, bản refactor kém MAE +$1.10 [0.86, 1.36]. Câu "tương đương/tốt hơn" trong báo cáo refactor chỉ đúng với F2–F4.
- **An toàn phục vụ tốt hơn hẳn.** Trong 11 ca đầu vào lỗi, bản refactor từ chối 10; ca còn lại là ngày năm 2027, chỉ bị chặn ở CLI. Bản gốc định giá 7 ca (có ca ra $0) và ném exception ở 2 ca. Lỗi một dòng không còn làm hỏng cả batch. Gọi lẻ trùng gọi lô. Vách giao năm còn −2.73%, gần bằng mức rơi cuối quý thật. Ba báo giá Allentown ↔ New York tăng từ ~$155 lên $197–203.
- **Đơn giản và nhanh hơn.** Fit mỗi fold 0.4–0.6 giây so với 15–51 giây; tất định; phân rã giá được thành tích các hệ số.
- **Chặn merge (P0): nhánh không tự train lại được.** `train.py` import `fstats` từ `.agents/skills/`, thư mục này bị `.gitignore` loại khỏi repo. Trên bản sao sạch, `train.py --validate` dừng với `ModuleNotFoundError`. **Cập nhật:** đã sửa trong cây làm việc, chưa commit (mục 7).
- **Bốn tuyên bố cần sửa:** chốt chặn "12,000/12,000 đạt" dựa trên bucket thô; chặn horizon chỉ có ở CLI; CUSUM báo động 28/61 ngày mà không được diễn giải; "khắc phục triệt để" trong khi F1 kém hơn.

---

## 2. Bảng so sánh tổng

| Tiêu chí | `main` (f913a36) | `baseline-f913a36` (7752f48) | Ai hơn |
|---|---|---|---|
| RMSE trung bình 4 fold | $43.15 | $46.15 | main |
| MAE trung bình 4 fold | $29.77 | $30.86 | main |
| MAE F2–F4 (≥6 tháng train) | ngang | ngang (−$0.01 [−0.15, +0.12]) | hoà |
| MAE thành phố mới | $39.13 | $38.61 (−$0.52 [−1.37, +0.34]) | hoà |
| Lệch ≤5% (F1 / F2–F4) | 99.79% / 99.84–99.89% | 99.02% / 99.78–99.89% | main ở F1 |
| Đầu vào lỗi bị từ chối (11 ca thử, không tính 2 ca thiếu giá trị được điền theo thiết kế) | 2 (thêm 2 ca exception) | 10 | baseline |
| Một dòng lỗi trong batch 20 | cả batch lỗi | 18 có giá, 2 NaN | baseline |
| Gọi lẻ vs gọi lô (1,500 chuyến) | lệch TB 0.16%, tối đa 0.77% | 0 | baseline |
| 31/12 → 01/01, cùng chuyến | −9.57% | −2.73% | baseline |
| Ba báo giá Allentown ↔ New York | $154.67–160.12 | $196.83–203.17 | baseline |
| Chốt chặn ±10% quãng đường (12,000 chuyến) | 3 dưới, 21 trên, 19 thiếu mẫu | 0 dưới, 20 trên, 19 thiếu mẫu | baseline |
| Fit một fold (ba model chạy song song trên cùng máy) | 15–51 s | 0.4–0.6 s | baseline |
| Phụ thuộc seed | có (HGB 3 seed) | không | baseline |
| Train lại từ repo sạch | được | **không** (thiếu `.agents/`) | main |
| Tái lập đầu ra đã commit | trùng byte | trùng byte (khi có `fstats`); `.joblib` khác hash | main |
| Test tự động | không có | 7 test bất biến | baseline |
| Dashboard replay, gate replay, nghiên cứu MLP | có | không | main |

---

## 3. Chất lượng dự báo: đối đầu trên cùng dữ liệu

### Theo fold (cùng 37,785 dòng)

| Fold | RMSE main | RMSE baseline | MAE main | MAE baseline | Lệch ≤5% main | Lệch ≤5% baseline |
|---|---:|---:|---:|---:|---:|---:|
| F1 (train 01–04, chấm 05–06) | 48.93 | **61.18** | 33.53 | **37.95** | 99.79% | 99.02% |
| F2 (01–06 → 07–08) | 41.14 | 41.32 | 28.43 | 28.58 | 99.89% | 99.89% |
| F3 (01–07 → 08–09) | 41.07 | 40.54 | 28.51 | 28.22 | 99.86% | 99.81% |
| F4 (01–08 → 09–10) | 41.46 | 41.57 | 28.60 | 28.70 | 99.84% | 99.78% |

Số của bản refactor khớp đúng bảng trong báo cáo của nó. Báo cáo refactor gộp 4 fold thành một RMSE ($47.04), trong khi bản gốc báo trung bình của 4 RMSE fold ($43.15). Đặt cùng cách tính thì là $46.15 so với $43.15.

### Khoảng cách nằm ở đâu

- **Chỉ ở F1, và chủ yếu ở chuyến đường dài.** Trong F1, MAPE của bản refactor là 1.54% (1,200–2,000 dặm) và 1.70% (>2,000 dặm), so với 1.36% và 1.42% của bản gốc; bias −0.9% so với −0.7%. Ở F2–F4, MAPE theo từng khoảng quãng đường chênh không quá 0.12 điểm; bản refactor tốt hơn ở chặng dưới 150 dặm (1.37% so với 1.49%).
- **Không do bỏ HGB.** Thêm lại HGB vào bản refactor chỉ gỡ được $1.29 RMSE ở F1 [0.95, 1.66].
- **Không do EIV, Lane EB hay harmonics.** Theo ablation của chính nhánh refactor, bỏ từng thành phần này đều làm F1 tệ hơn. Nguyên nhân còn mở. Để so sánh: Ridge đã chỉnh trên code gốc (bản phản biện `f913a36`) có RMSE F1 là $52.33.
- **Bias theo horizon như nhau.** Cả hai trôi dần về khoảng −0.5% ở tuần thứ 9; cả hai đều cần hiệu chỉnh mức từ nhãn.
- **DM-HLN trên 61 ngày của F4:** p = 0.49, không phân biệt được hai model.

### Có nên lo về F1?

Model cuối của cả hai nhánh train trên 10 tháng, nên chế độ F2–F4 mới là chế độ dùng thật. Rủi ro của F1 xuất hiện khi phải train lại sau một đứt gãy dữ liệu, hoặc cho một thị trường mới chỉ có vài tháng lịch sử. Khi đó bản refactor cần thêm biện pháp (ví dụ giữ HGB tuỳ chọn hoặc tăng co hệ số) và cần được đo lại.

---

## 4. An toàn khi phục vụ

Cùng một chuyến cơ sở (`TE-000001`, Flatbed 331 dặm), thay từng trường:

| Đầu vào | main | baseline |
|---|---|---|
| `equipment` = "Step Deck" / "dry van" | $797.87 (định giá như Dry Van) | từ chối |
| `distance` = 0 | **$0.00** | từ chối |
| `distance` = NaN | exception | từ chối |
| `market_index` = 9.0 (sai đơn vị) | $2,251.24 | từ chối |
| `weight` = 480,000 | $790.90 | từ chối |
| Toạ độ (0, 0) | $497.67 | từ chối |
| Ngày "not-a-date" | exception | từ chối |
| Ngày 31/12/2027 | $939.87 | **$1,069.69** (chỉ CLI chặn) |
| `market_index` = NaN, `weight` = NaN | có giá (điền thay thế) | có giá (điền thay thế) |

- **Horizon.** `predict.py` của bản refactor gọi `verify_manifest` và dừng nếu ngày lớn nhất trong file vượt `valid_until`. Nhưng `model.predict` không kiểm tra, nên một API gọi thẳng model vẫn định giá năm 2027, cao hơn tháng 12/2025 khoảng 25% do xu hướng ngoại suy. Nên đưa kiểm tra horizon vào tầng model hoặc hợp đồng đầu vào.
- **Viết hoa/thường.** "dry van" bị từ chối thay vì chuẩn hoá. Đây là lựa chọn an toàn, nhưng nên quyết định có chủ đích.

---

## 5. Tuyên bố của báo cáo refactor so với kiểm chứng

| Tuyên bố | Kết quả kiểm chứng |
|---|---|
| Score 4 fold 98.696, MAE $30.89, RMSE $47.04 | **Đúng.** Tái lập chính xác |
| "Đơn giản hơn nhưng tương đương/tốt hơn" | **Đúng một phần.** Ngang ở F2–F4 và thành phố mới; kém ở F1 (MAE +$4.42); gộp 4 fold kém MAE +$1.10 [0.86, 1.36] |
| "Khắc phục triệt để toàn bộ lỗi sản xuất" | **Phần lớn.** Còn horizon ở tầng model; không train lại được từ repo |
| Bỏ HGB vì chỉ đổi MAE −$0.14 | **Đúng** (−$0.138 [−0.225, −0.053]); nhưng ở F1, HGB gỡ được $1.29 RMSE |
| `quote_signal` là rò rỉ, \|r\| = 0.997 | **Đúng** |
| Gate nhãn 6-MAD cách ly 677 dòng | **Đúng.** Trùng với dải RPM, nên tập test hai nhánh giống nhau |
| EIV giảm MAE $4.69 | **Đúng theo ablation**, và không có rò rỉ: lúc chấm, model dùng index của chính từng dòng. Lợi ích lớn ở F4 (RMSE 53.35 → 41.57) phù hợp với việc hệ số không bị suy giảm truyền đúng mức dịch chuyển index giữa các kỳ |
| Xu hướng liên tục, vách giao năm −2.63% | **Đúng** (tôi đo −2.73% trên một chuyến khác); gần mức rơi cuối quý thật (−3.11% ngày 30/9 → 1/10) |
| Allentown: "0 báo giá dưới envelope" | **Đúng** với chốt chặn ±10% quãng đường |
| Chốt chặn: `{'OK': 12000}` | **Do bucket quãng đường thô.** Với lân cận ±10% (cách đã dùng trong bản phản biện), vẫn có 20 báo giá trên envelope (10–31/12) và 19 ca thiếu mẫu so sánh |
| Ngưỡng score 95% chỉ bật khi lệch +5.2% / −4.9% | **Đúng**, và giống hệt bản gốc |
| CUSUM: 28 ngày báo động trên F4 | **Số đúng, chưa được diễn giải.** σ lấy từ chính chuỗi đang giám sát, k = 0.5σ ≈ 0.12%. Các ngày báo động có bias trung bình −0.36%, tức đây là drift thật chứ không phải nhiễu. Với thiết kế phát hiện lệch 0.5% và σ hiệu chuẩn trên F2: 0 báo động ở F2, 27 ở F4. Với lệch 1%: 0 ở cả hai. Cần chọn δ theo dung sai kinh doanh và nối báo động với hành động (hiệu chỉnh mức lag 1 ngày giảm MAE F4 từ $28.70 xuống $28.43) |
| Manifest kiểm tra SHA-256 | **Đúng, nhưng** train lại cho `.joblib` khác hash dù mọi dự báo và 735 metric trùng khớp. Manifest được ghi lại cùng lúc nên không lỗi, nhưng không dùng hash artifact để chứng minh tái lập được |
| Tái lập: "chạy 4 lệnh README" | **Không đúng trên repo sạch.** Thiếu `.agents/skills/forecast-evaluation/scripts/fstats.py`. `requirements.txt` vẫn thiếu `python-docx` và `reportlab`, không có lock file |

---

## 6. Những gì chỉ `main` có

- **Dashboard replay** (`reports/Spotter_AI_Pricing_Dashboard.html`, `src/generate_pricing_dashboard.py`) và **gate dữ liệu cho replay** (`src/data_quality.py`) từ `c0667d4`.
- **Nghiên cứu MLP** và bảng dữ liệu theo chuyến (`aa90aaa`). Kết luận của chính chuỗi review là MLP không thay được model chính.
- **Các bản review** (`Spotter_AI_V1_Review.md`, `Spotter_AI_Critique_f913a36.md`, `Spotter_AI_Review_87debaa.md`, `Spotter_AI_Review_aa90aaa.md`) và thư mục bằng chứng.

Dashboard và gate replay đang gọi model gốc. Nếu chọn model refactor, cần nối lại chúng với `FreightRateModel` và `src/contracts.py`.

---

## 7. Đề xuất

| Ưu tiên | Việc | Tiêu chí hoàn tất |
|---|---|---|
| **P0 · đã sửa** | `src/fstats.py` đưa vào repo; `train.py` dùng `from src import fstats as fs` | Đạt: `train.py --validate` chạy trên bản xuất sạch không có `.agents/` |
| **P0 · đã sửa** | `requirements.txt` thêm `python-docx`, `reportlab`; thêm `requirements.lock` ghim đúng phiên bản trong manifest; README cài từ lock | Đạt: venv mới dựng từ lock chạy đủ README và `python -m src.generate_report` |
| **P1** | Đưa kiểm tra horizon vào `model.predict` hoặc `contracts.py` | Ngày ngoài `valid_until` bị từ chối khi gọi model trực tiếp |
| **P1** | Đổi chốt chặn sang lân cận ±10% quãng đường, hoặc báo cả hai | Báo cáo ghi rõ 20 ca trên envelope và 19 ca thiếu mẫu |
| **P1** | Sửa câu kết luận: "ngang ở ≥6 tháng train, kém ở 4 tháng"; điều tra F1 | Báo cáo có bảng theo fold đặt cạnh bản gốc |
| **P1** | Thiết kế lại CUSUM: δ theo dung sai kinh doanh, σ và h hiệu chuẩn trên giai đoạn ổn định, nối với hiệu chỉnh mức | Backtest ghi số báo động giả và độ trễ phát hiện |
| **P2** | Lưu artifact ổn định byte, hoặc so tái lập bằng dự báo thay cho hash `.joblib` | Kiểm tra tái lập không phụ thuộc chi tiết pickle |
| **P2** | Mang dashboard và gate replay từ `main` sang, nối với model mới | Dashboard chạy với `FreightRateModel` |

**Hướng merge gợi ý:** lấy `baseline-f913a36` làm nền code production, sửa hai mục P0, rồi cherry-pick dashboard, gate replay và các báo cáo review từ `main`.

---

## Kiểm chứng sau khi sửa P0

Trên bản xuất sạch của cây làm việc (`git ls-files -co --exclude-standard`, không có `.agents/`, `.venv`), trong venv mới dựng chỉ từ `requirements.lock` (Python 3.13.12):

| Bước | Kết quả |
|---|---|
| `pip check` | Không lỗi phụ thuộc |
| `python train.py --validate` | Chạy hết (khoảng 90 giây) |
| `python predict.py` | Qua kiểm tra manifest; 12,000 dự báo |
| `python score.py ...` | Hợp lệ 12,000 + 31 dòng |
| `python tests/test_invariants.py` | 7/7 PASS |
| `python -m src.fstats selftest` | PASS |
| `python -m src.generate_report` | Sinh được PDF, DOCX, MD |
| So với bản đã commit | `validation_predictions.csv` và `december_chart_inputs.csv` trùng từng byte; 731/732 metric trùng, chỉ khác một thời gian chạy; `inference_summary.json` chỉ khác hash artifact (mục P2) |

## Phụ lục. Cách chạy lại

```bash
S=$(mktemp -d)
git archive f913a36 | tar -x -C $S/orig    # hoặc main: model không đổi
git archive 7752f48 | tar -x -C $S/base
mkdir -p $S/base/.agents/skills/forecast-evaluation/scripts
cp .agents/skills/forecast-evaluation/scripts/fstats.py $S/base/.agents/skills/forecast-evaluation/scripts/
E=reports/compare_baseline_vs_main_evidence
python -I $E/c01_dump_predictions.py $S/orig orig p_orig.csv
python -I $E/c01_dump_predictions.py $S/base refactor p_ref.csv
python -I $E/c01_dump_predictions.py $S/base refactor_hgb p_refhgb.csv
python -I $E/c02_compare.py . data/train_test.csv
python -I $E/c03_serving_checks.py $S/orig orig s_orig
python -I $E/c03_serving_checks.py $S/base refactor s_ref
python -I $E/c04_monitoring_and_outputs.py . $S/orig $S/base data/train_test.csv data/validation.csv
```

`c02` và `c04` cần `fstats.py` / `decide.py` của bộ skill `forecast-evaluation` / `forecast-decision` tại `~/.claude/skills/`. Log của lần chạy dùng trong báo cáo nằm cùng thư mục (`c00`–`c04`). Thời gian fit là của một lần chạy trên máy thử nghiệm.
