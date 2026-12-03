# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO) cho baseline và cho cả ba vòng. Mỗi vòng train lại từ weight COCO trên toàn bộ nhãn đã có, cùng cấu hình (50 epoch, imgsz 640, batch 8, `freeze=23`, seed 19). Train chạy bằng `tools/train.py` trên CPU (torch 2.15, ultralytics 8.4.214), không đổi cấu hình của kit.
- **Số ảnh test và số box theo từng lớp:** 30 ảnh (R04, R05, R06), 98 box: `car` 82, `truck` 7, `pedestrian` 9. Test chốt ở commit `db3492a`, trước mọi kết quả model.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** dùng `al.py init --seed 42` và giữ nguyên danh sách. Lệnh chọn xoay vòng qua các đoạn ghi nên 20 ảnh trải đủ bảy đoạn của pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh, các ảnh cùng đoạn cách nhau ít nhất 3 giây. Tôi muốn tập train đầu có nhiều bối cảnh nhất (ngược sáng, bóng râm, đường vắng, bãi đỗ) thay vì nhiều ảnh gần giống nhau của một đoạn. Tập này thưa vật: 43 box (car 33, truck 7, pedestrian 3), 4/20 ảnh không có box.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Pickup có giá thang trên nóc: box tính cả giá vì giá gắn cố định vào xe. Pickup kéo rơ-moóc: box dừng ở cản sau, không tính móc kéo và rơ-moóc.
  - Xe tiện ích khung hở chở người, giống xe golf (d19_157, d19_286, cùng đoạn R07): bỏ, coi như xe golf.
  - Box model gợi ý chia một xe thành hai phần (d19_205): gộp thành một box. Box gợi ý ôm hai xe đỗ chồng nhau (d19_129): tách thành hai box.
  - Vật bị che mà phần nhìn thấy thấp hơn 16 px thì bỏ dù box gợi ý cao hơn ngưỡng (d19_014, d19_207).
  - Van giao hàng thân kín có logo, không có kính hông (d19_008, d19_017): `truck`.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.624 | 0.776 | 0.776 | 0.776 | 0.862 | 0.241 | 0.769 |
| round0 | 20 | 0.513 | 0.802 | 0.786 | 0.794 | 0.896 | 0.300 | 0.342 |
| round1 | 35 | 0.667 | 0.818 | 0.827 | 0.822 | 0.911 | 0.383 | 0.707 |
| round2 | 50 | 0.632 | 0.820 | 0.837 | 0.828 | 0.922 | 0.317 | 0.658 |

TP / FP / FN theo lớp ở conf ≥ 0,25 (từ `metrics.json`):

| Model | car | truck | pedestrian |
|---|---|---|---|
| baseline | 66 / 9 / 16 | 4 / 11 / 3 | 6 / 2 / 3 |
| round0 | 71 / 9 / 11 | 2 / 4 / 5 | 4 / 6 / 5 |
| round1 | 73 / 11 / 9 | 3 / 4 / 4 | 5 / 3 / 4 |
| round2 | 75 / 12 / 7 | 2 / 2 / 5 | 5 / 4 / 4 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 56 / 5 / 1 / 10 / 10 | d19_271 (0,941), d19_075 (0,940), d19_051 (0,920): cảnh đông, nhiều xe đỗ chồng nhau. d19_075 và d19_051 có một xe tải lớn ở gần cùng một xe tải nhỏ phía sau, model round0 (mới thấy 7 box truck) cho nhiều box car/truck quanh 0,5. d19_075 có 3 box truck gợi ý, sau khi soát còn 2. |
| round2 | 15 / 15 | 32 / 4 / 1 / 7 / 5 | d19_286 (0,732): xe tiện ích khung hở ở giữa đường, model vừa đoán car vừa đoán truck trên cùng một vật (cả hai box bị xóa). d19_207 (0,695): ngược sáng, nhiều xe xa sát ngưỡng 16 px. d19_048, d19_061 (0,5): model không ra box nào nên nhận điểm 0,5 theo luật ảnh rỗng, cả hai được duyệt với 0 box. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** mAP50 cao nhất ở round1 (0,667, +0,043 so với baseline). Round2 còn 0,632, chỉ hơn baseline 0,008. Precision, recall và F1 tăng đều qua các vòng (F1 0,776 → 0,828) vì lớp `car` chiếm 82/98 box test. Theo lớp: `car` +0,060 (0,862 → 0,922), `truck` +0,076 (0,241 → 0,317), `pedestrian` −0,111 (0,769 → 0,658).
- **Lớp cải thiện nhiều nhất và kém nhất:** `car` cải thiện ổn định nhất: FN giảm từ 16 xuống 7. Phần lớn lỗi của baseline là quy ước lớp khác nhau. COCO gọi nhiều SUV và pickup là `truck`, ví dụ d19_037, d19_184, d19_220, d19_280. Sau khi học guideline "pickup thùng thấp → car", model hết nhầm các ảnh này. `truck` vẫn kém nhất về giá trị tuyệt đối. Test chỉ có 7 box truck và tập train tích lũy 17 box truck, nên model hay gọi xe tải nhỏ và van chở hàng là `car`. `pedestrian` là lớp duy nhất giảm so với baseline. Round0 chỉ có 3 box người nên AP50 rơi còn 0,342. Đầu phân loại được fine-tune với quá ít mẫu dương làm mất phần COCO vốn đã tốt. Round1 và round2 thêm 8 box người, AP hồi lên 0,707 rồi 0,658, nhưng chưa vượt baseline.
- **Lỗi theo ID ảnh (model round2):**
  - *Bỏ sót:* d19_272. Cả 3 box `truck` (van và xe tải nhỏ ở 2–59, 148–222, 339–381 theo trục x) đều bị bỏ sót: xe ở 148–222 được đoán là `car` (0,42), hai xe còn lại không có dự đoán đạt ngưỡng. Giả thuyết: các xe này có hình hộp và kích thước gần xe con, train chỉ có 17 box truck nên ranh giới van/truck ↔ car chưa học được. d19_042: người cao 31 px nhưng chỉ rộng 11 px, đứng trong bóng cây (369–380) bị bỏ sót. Giả thuyết: vật mảnh, tối, ít mẫu người nhỏ trong tập train.
  - *Nhận nhầm:* d19_084, `pedestrian` 0,64 trên thân một xe buýt (248–380) và 0,30 trên xe shuttle bên trái. Giả thuyết: xe buýt không được gán nên không có lớp nào "hút" vật này. Lớp `pedestrian` được khởi tạo từ `person` của COCO và chỉ có 11 box để điều chỉnh, nên khối cao thẳng đứng bị gán nhầm. d19_253, `pedestrian` 0,74 trên người đang đạp xe (439–466). Guideline loại người đạp xe nhưng prior `person` của COCO vẫn nhận.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** ảnh round0 trải đều 7 đoạn ghi, thưa vật (2,15 box/ảnh, 4 ảnh rỗng). Ảnh model chọn ở round1 dày gấp đôi (4,8 box/ảnh, không ảnh rỗng) và dồn vào R07 (5) và R08 (4): bãi đỗ, dãy xe chồng nhau, xe tải đậu cạnh xe con. Đó đúng là các cảnh car/truck dễ nhầm. Pre-label ở round1 sai nhiều: trên 72 box gợi ý, tôi xóa 10 và phải thêm 10 box bị sót. Vì vậy ảnh model chọn thực sự chứa thông tin mới. Round2 trải lại nhiều đoạn hơn (7 đoạn), 2,93 box/ảnh, có 2 ảnh rỗng do luật "ảnh không có box nhận 0,5". Tỷ lệ box gợi ý được giữ nguyên gần như không đổi (56/72 = 78% ở round1, 32/42 = 76% ở round2), nên model chưa ổn hơn rõ rệt trên các cảnh nó chọn.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi:**
  - Test chỉ có 7 box truck và 9 box người, nên một box đúng hoặc sai làm recall của lớp đó đổi 11–14 điểm phần trăm. Mức giảm mAP50 0,667 → 0,632 giữa round1 và round2 chủ yếu do truck mất 1 TP (3 → 2) và pedestrian thêm 1 FP. Mức này nằm trong nhiễu của phép đo, chưa đủ để kết luận round2 kém hơn.
  - Ba đoạn R04–R06 không có trong pool, nên kết quả nói về khả năng tổng quát sang đoạn mới nhưng không đại diện cho mọi bối cảnh. Ví dụ, test không có cảnh đêm.
  - Mỗi vòng chỉ chạy một seed và không có nhóm đối chứng chọn ảnh ngẫu nhiên. Vì vậy chưa tách được bao nhiêu phần cải thiện đến từ active learning và bao nhiêu đến từ việc có thêm 15 ảnh.
  - Nhãn test cũng có thể sai. Ví dụ, ở d19_253, xe tải thùng thuê (box truck) được gán `car` trong lúc chốt test. Theo guideline đây là `truck`, và model round2 đoán đúng `truck` 0,85 nhưng bị tính là FP + FN. Tôi giữ nguyên test vì đã chốt trước khi train.
- **Tôi dừng ở vòng nào, vì sao, và sẽ làm gì nếu có thêm hai giờ:**
  - Tôi dừng ở round2 vì rubric chấm đến round2. Round2 đã sinh `selections/round3.txt` (15 ảnh) và `prelabels/round3.xml`, tôi để trong repo cho vòng tự chọn.
  - Nếu có thêm hai giờ: làm round3, và chạy một nhánh đối chứng chọn 15 ảnh ngẫu nhiên mỗi vòng với cùng cấu hình, để so active learning với chọn ngẫu nhiên.
  - Chạy lại mỗi vòng với 2–3 seed để có khoảng dao động của mAP.
  - Ưu tiên gán thêm ảnh có người và xe tải trong pool, vì hai lớp này đang thiếu mẫu nhất.
