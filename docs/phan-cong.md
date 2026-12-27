# Kế hoạch phân công chi tiết (4 tuần)

- Học phần: Xử lý ảnh số (`DIPR430685`)
- Mã lớp: `261DIPR430685_01`
- Giảng viên hướng dẫn: ThS. Phù Khắc Anh
- Đề tài 21: Nhận dạng chữ số viết tay (MNIST, mở rộng phân tích EMNIST Letters)

## I. Phân công tổng thể

| Mã SV | Thành viên | Vai trò | Nội dung chính | Điểm |
| :--- | :--- | :---: | :--- | :---: |
| `24110173` | Trần Đặng Thị Kim Cương | SV1 | Xử lý ảnh và đánh giá thực nghiệm | 105 |
| `24110211` | Nguyễn Minh Hiếu | SV2 | Dữ liệu, mô hình CNN cơ bản và phân tích kết quả | 115 |
| `24110210` | Lê Nguyễn Thanh Hiền | SV3 | Cải tiến mô hình, giao diện demo và tích hợp hệ thống | 110 |
| | Tổng cộng | | 15 tiêu chí chấm điểm | 330 |

## II. Kế hoạch phân công chi tiết từng người

### 1. Trần Đặng Thị Kim Cương (24110173, SV1, 105 điểm)

Phụ trách xử lý ảnh và đánh giá thực nghiệm.

#### Nhiệm vụ cụ thể

| Mục | Công việc | Sản phẩm | Điểm | Hạn |
| :---: | :--- | :--- | :---: | :---: |
| 1.1 | Phân tích bài toán, khảo sát đặc điểm ảnh đầu vào, Histogram và xây dựng sơ đồ pipeline tổng thể | `members/TranDangThiKimCuong/docs/01-khao-sat.md`, `docs/diagrams/pipeline-tong-the.drawio` | 20 | T1 N3 |
| 1.2 | Cài đặt các bước tiền xử lý ảnh (MNIST và ảnh viết tay thực tế) và tăng cường ảnh, có minh họa trước và sau | `src/data/preprocessing.py`, `src/data/augmentation.py`, `tests/test_preprocessing.py` | 20 | T2 N2 |
| 2.2 | Thực hiện thực nghiệm, đo lường và thu thập kết quả các mô hình trên cùng một chương trình | `src/evaluation/evaluate.py`, `results/runs/` | 25 | T3 N6 |
| 3.2 | Ghi lại quá trình khảo sát, thử nghiệm, lựa chọn và đánh giá giải pháp của nhóm | `members/TranDangThiKimCuong/docs/02-nhat-ky.md` | 20 | T4 N2 |
| 3.5 | Chuẩn hóa hình thức trình bày và kiểm tra tính học thuật cho toàn bộ báo cáo | `members/TranDangThiKimCuong/docs/03-ra-soat.md`, `docs/doi-chieu-yeu-cau.md` | 20 | T4 N6 |

#### Nội dung lập trình

`src/data/preprocessing.py`
- Chuyển ảnh màu sang ảnh xám (`cv2.cvtColor`).
- Lọc nhiễu Gaussian (`cv2.GaussianBlur`).
- Phân ngưỡng tự động Otsu hoặc Adaptive Threshold (`cv2.threshold`, `cv2.adaptiveThreshold`).
- Áp dụng phép toán hình thái nhẹ (`cv2.MORPH_OPEN`, `cv2.MORPH_CLOSE`) nếu cần khử nhiễu hạt hoặc nối nét đứt.
- Đảo màu nền và nét chữ về chuẩn nền đen nét trắng (`cv2.subtract(255, img)`).
- Xác định vùng chứa chữ số bằng đường bao (`cv2.findContours`).
- Cắt ảnh sát chữ số, giữ nguyên tỷ lệ và thêm viền đệm.
- Căn giữa chữ số và đưa ảnh về kích thước `28 x 28`.
- Chuẩn hóa giá trị pixel về `float32` trong `[0, 1]` (chỉ chuẩn hóa một lần duy nhất tại đây).
- Tách riêng hàm cho ảnh MNIST (`preprocess_mnist`) và ảnh thực tế (`preprocess_external_image`, có kiểm tra ảnh trống và trả ảnh trung gian từng bước).

`src/data/augmentation.py`
- Xoay ảnh ở góc nhỏ.
- Dịch chuyển ảnh theo trục ngang và dọc.
- Thay đổi tỷ lệ phóng to hoặc thu nhỏ nhẹ.
- Tạo biến thể ảnh chỉ dùng trong lúc huấn luyện, không áp dụng cho tập validation hay test.

`src/evaluation/evaluate.py`
- Tính Accuracy, Precision, Recall, F1-score (từng lớp từ 0 đến 9 và trung bình macro) và thời gian dự đoán mỗi ảnh (`ms_per_image`).
- Đánh giá mô hình CNN cơ bản của Minh Hiếu và mô hình CNN cải tiến của Thanh Hiền trên cùng quy trình.
- Xuất tệp dự đoán chi tiết từng ảnh (`predictions.csv`) gắn với `sample_id` để phục vụ phân tích lỗi.
- Xuất bảng tổng hợp kết quả thực nghiệm (`metrics.csv`, `runs.csv`) theo biểu mẫu trong `results/templates/`.

#### Những sản phẩm Kim Cương cần bàn giao

| Người nhận | Sản phẩm |
| :--- | :--- |
| Minh Hiếu | Hàm tiền xử lý MNIST (`preprocess_mnist`) |
| Minh Hiếu | Tệp dự đoán chi tiết (`predictions.csv`) để phân tích lỗi |
| Thanh Hiền | Hàm xử lý ảnh tải lên từ giao diện (`preprocess_external_image`) |
| Thanh Hiền | Hàm tăng cường dữ liệu (`augment_image`) |
| Thanh Hiền | Bảng số liệu kết quả thực nghiệm (`metrics.csv`) để so sánh mô hình |
| Cả nhóm | Sơ đồ pipeline và hình ảnh minh họa trước/sau từng bước xử lý |

### 2. Nguyễn Minh Hiếu (24110211, SV2, 115 điểm)

Phụ trách dữ liệu, mô hình CNN cơ bản và phân tích kết quả. Phần dữ liệu và mô hình cơ bản cần làm sớm nhất vì Kim Cương và Thanh Hiền đều dùng lại tập chia cố định và mô hình gốc này.

#### Nhiệm vụ cụ thể

| Mục | Công việc | Sản phẩm | Điểm | Hạn |
| :---: | :--- | :--- | :---: | :---: |
| 2.1 | Chuẩn bị dữ liệu MNIST, kiểm tra nhãn, thống kê phân bố lớp, chia tập cố định và quản lý ảnh viết tay thực tế | `src/data/dataset.py`, `data/splits/`, `tests/test_dataset_baseline.py` | 20 | T1 N2 |
| 1.3 | Xây dựng mô hình CNN cơ bản (V0), giải thích nguyên lý, kích thước trung gian và các tham số quan trọng | `src/models/baseline_model.py`, `src/training/train_baseline.py`, `models/baseline/baseline.keras` | 30 | T1 N7 |
| 2.3 | Phân tích kết quả định lượng và định tính, lập ma trận nhầm lẫn và tìm nguyên nhân các trường hợp dự đoán sai | `src/evaluation/error_analysis.py`, `members/NguyenMinhHieu/docs/01-phan-tich-loi.md`, `results/analysis/` | 20 | T4 N1 |
| 3.3 | Tổng hợp và chuẩn hóa hình minh họa, sơ đồ kiến trúc, đường học Loss/Accuracy, Feature Map và bảng biểu | `src/evaluation/visualize.py`, `results/figures/` | 25 | T4 N3 |
| 3.4 | Tập hợp, chuẩn hóa trích dẫn và quản lý danh mục tài liệu tham khảo đúng chuẩn IEEE | `members/NguyenMinhHieu/docs/02-nguon.md`, `docs/tai-lieu-tham-khao.md` | 20 | T4 N3 |

#### Nội dung lập trình

`src/data/dataset.py`
- Tải 70.000 ảnh từ [Kaggle MNIST in CSV](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv) bằng `src/data/mnist_csv.py`.
- Kiểm tra dữ liệu, kiểu giá trị và nhãn từ 0 đến 9.
- Thống kê số lượng mẫu ở từng lớp.
- Chia phân tầng cố định với `SEED = 42` và lưu chỉ số vào `data/splits/` để cả nhóm dùng chung.
- Đọc và quản lý bộ ảnh viết tay thực tế theo `data/external/manifest.csv`.

| Tập dữ liệu | Số lượng ảnh |
| :--- | :---: |
| Training | 54.000 |
| Validation | 6.000 |
| Testing | 10.000 |
| Tổng cộng | 70.000 |

`src/models/baseline_model.py`
Xây dựng kiến trúc CNN cơ bản (V0):

```text
Input (28 x 28 x 1)
  -> Conv2D (32 bộ lọc, 3 x 3, ReLU)
  -> MaxPooling2D (2 x 2)
  -> Conv2D (64 bộ lọc, 3 x 3, ReLU)
  -> MaxPooling2D (2 x 2)
  -> Flatten
  -> Dense (128, ReLU)
  -> Dense (10, Softmax)
```

`src/training/train_baseline.py`
- Nhận dữ liệu đã chia từ `src.data.dataset.load_dataset()`.
- Gọi hàm tiền xử lý `src.data.preprocessing.preprocess_mnist()` của Kim Cương.
- Huấn luyện CNN cơ bản và ghi lại đầy đủ cấu hình (`epoch`, `batch_size`, `optimizer`, `learning_rate`) cùng lịch sử huấn luyện.
- Lưu mô hình tại `models/baseline/baseline.keras`.

`src/evaluation/error_analysis.py`
- Đọc tệp `predictions.csv` do Kim Cương xuất.
- Lập và vẽ ma trận nhầm lẫn `10 x 10` (hàng là nhãn thật, cột là nhãn dự đoán).
- Xác định các cặp chữ số hay bị nhầm lẫn.
- Trích xuất hình ảnh các trường hợp nhận dạng đúng và sai theo `sample_id`.
- Phân tích nguyên nhân và gửi đề xuất hướng khắc phục cho Kim Cương và Thanh Hiền.

`src/evaluation/visualize.py`
- Vẽ biểu đồ phân bố dữ liệu theo lớp.
- Vẽ đường học Accuracy và Loss của quá trình huấn luyện.
- Minh họa Feature Map ở các lớp tích chập.
- Chuẩn hóa biểu đồ so sánh với cùng thang đo, tên trục, đơn vị và xuất ảnh vào `results/figures/`.

#### Những sản phẩm Minh Hiếu cần bàn giao

| Người nhận | Sản phẩm |
| :--- | :--- |
| Kim Cương | Bộ dữ liệu và 10 ảnh mẫu (đủ 10 lớp) để khảo sát |
| Kim Cương | Mô hình CNN cơ bản (`baseline.keras`) để đánh giá |
| Thanh Hiền | Dataset và bộ chỉ số phân chia cố định (`data/splits/`) |
| Thanh Hiền | Mã nguồn và mô hình CNN cơ bản (V0) |
| Thanh Hiền | Danh sách lỗi nhận dạng trên tập validation cần cải tiến |
| Cả nhóm | Biểu đồ chuẩn hóa (`results/figures/`) và danh mục tài liệu tham khảo IEEE (`docs/tai-lieu-tham-khao.md`) |

### 3. Lê Nguyễn Thanh Hiền (24110210, SV3, 110 điểm)

Phụ trách cải tiến mô hình, giao diện demo và tích hợp hệ thống.

#### Nhiệm vụ cụ thể

| Mục | Công việc | Sản phẩm | Điểm | Hạn |
| :---: | :--- | :--- | :---: | :---: |
| 1.4 | Đề xuất và triển khai cải tiến CNN so với bản gốc của Minh Hiếu theo từng bước có kiểm soát | `src/models/improved_model.py`, `src/training/train_improved.py`, `models/improved/improved.keras` | 20 | T3 N2 |
| 1.5 | Xây dựng giao diện demo Streamlit cho phép nạp ảnh, chụp camera, vẽ trực tiếp và xem ảnh trung gian từng bước | `src/app/streamlit_app.py`, `src/app/predict.py`, `tests/test_improved_predict.py` | 20 | T3 N3 |
| 2.4 | So sánh trực tiếp mô hình cải tiến với CNN cơ bản và giữa các kỹ thuật tiền xử lý | `src/evaluation/compare.py`, `members/LeNguyenThanhHien/docs/01-so-sanh.md`, `results/comparisons/` | 20 | T4 N1 |
| 2.5 | Đánh giá độ bền vững trên ảnh biến đổi, ảnh viết tay thực tế và phân tích khả năng mở rộng sang EMNIST Letters | `src/evaluation/robustness.py`, `members/LeNguyenThanhHien/docs/02-do-ben.md` | 25 | T4 N2 |
| 3.1 | Lập đề cương, tổng hợp đầy đủ 8 chương báo cáo (tối thiểu 40 trang) và đối chiếu 15 tiêu chí | `members/LeNguyenThanhHien/docs/03-de-cuong.md`, `docs/doi-chieu-yeu-cau.md` | 25 | T4 N4 |

#### Nội dung lập trình

`src/models/improved_model.py` và `src/training/train_improved.py`
Kế thừa mô hình CNN cơ bản của Minh Hiếu trên cùng tập chia dữ liệu và thử nghiệm lần lượt các phiên bản:

| Phiên bản | Nội dung thay đổi |
| :---: | :--- |
| V0 | CNN cơ bản của Minh Hiếu |
| V1 | V0 kết hợp Dropout |
| V2 | V1 kết hợp Batch Normalization |
| V3 | V2 kết hợp Data Augmentation của Kim Cương |

`src/app/streamlit_app.py` và `src/app/predict.py`
Xây dựng giao diện demo Streamlit với các chức năng:
- Tải ảnh chữ số viết tay từ máy tính.
- Chụp ảnh trực tiếp từ camera (`st.camera_input`).
- Vẽ chữ số trực tiếp trên khung vẽ (`streamlit-drawable-canvas`).
- Hiển thị ảnh gốc và các ảnh trung gian của từng bước tiền xử lý.
- Chọn mô hình CNN cơ bản (V0) hoặc CNN cải tiến (V3).
- Hiển thị nhãn dự đoán và biểu đồ xác suất của 10 chữ số (0 đến 9).
- Cảnh báo rõ khi người dùng đưa ảnh trống hoặc không phát hiện được nét chữ.

`src/evaluation/robustness.py`
- Thử nghiệm ảnh bị xoay ở nhiều góc khác nhau.
- Thử nghiệm ảnh thêm nhiễu.
- Thử nghiệm ảnh bị làm mờ.
- Thử nghiệm ảnh bị lệch vị trí khỏi tâm.
- Đánh giá trên bộ ảnh viết tay thực tế của 3 thành viên.
- Phân tích các thay đổi cần thiết khi mở rộng mô hình từ 10 chữ số sang 26 chữ cái tiếng Anh (EMNIST Letters).

`src/evaluation/compare.py`
So sánh trực tiếp hai mô hình trên cùng tập dữ liệu và điều kiện theo Accuracy (chênh lệch theo điểm phần trăm), Macro F1-score, thời gian dự đoán, dung lượng tệp mô hình và kết quả trên ảnh viết tay thực tế.

#### Những sản phẩm Thanh Hiền cần bàn giao

| Người nhận | Sản phẩm |
| :--- | :--- |
| Kim Cương | Mô hình CNN cải tiến (`improved.keras`) để đánh giá |
| Kim Cương | Bộ ảnh biến đổi cố định dùng chung để kiểm tra độ bền vững |
| Minh Hiếu | Kiến trúc và lịch sử huấn luyện của các phiên bản CNN cải tiến |
| Minh Hiếu | Dữ liệu phục vụ vẽ biểu đồ trực quan hóa |
| Cả nhóm | Giao diện demo Streamlit hoàn chỉnh (chạy được trên máy local và Docker) |
| Kim Cương | Bản báo cáo đã tổng hợp đủ 8 chương để rà soát hình thức |

## III. Những điểm bắt buộc phải trao đổi giữa ba thành viên

### 1. Kim Cương và Minh Hiếu

| Nội dung | Người cung cấp | Người sử dụng |
| :--- | :--- | :--- |
| Dữ liệu gốc và chỉ số chia tập | Minh Hiếu | Kim Cương |
| Hàm tiền xử lý MNIST | Kim Cương | Minh Hiếu |
| Mô hình CNN cơ bản (`baseline.keras`) | Minh Hiếu | Kim Cương |
| Tệp dự đoán chi tiết (`predictions.csv`) | Kim Cương | Minh Hiếu |
| Phân tích lỗi nhận dạng | Minh Hiếu | Kim Cương |
| Hình ảnh minh họa quá trình xử lý | Kim Cương | Minh Hiếu |

Hai bạn cần chốt định dạng dữ liệu đầu vào/đầu ra ngay từ tuần 1 để không bị lệch lúc ghép mô hình.

### 2. Minh Hiếu và Thanh Hiền

| Nội dung | Người cung cấp | Người sử dụng |
| :--- | :--- | :--- |
| Dataset và quy tắc chia tập (`data/splits/`) | Minh Hiếu | Thanh Hiền |
| Kiến trúc CNN gốc (V0) và cấu hình huấn luyện | Minh Hiếu | Thanh Hiền |
| Phân tích lỗi baseline để chọn hướng cải tiến | Minh Hiếu | Thanh Hiền |
| Kiến trúc và lịch sử huấn luyện CNN cải tiến | Thanh Hiền | Minh Hiếu |

Thanh Hiền bắt buộc dùng chung bộ chỉ số chia tập của Minh Hiếu để kết quả so sánh giữa V0 và V1 đến V3 có giá trị khoa học.

### 3. Thanh Hiền và Kim Cương

| Nội dung | Người cung cấp | Người sử dụng |
| :--- | :--- | :--- |
| Tiền xử lý ảnh cho giao diện (`preprocess_external_image`) | Kim Cương | Thanh Hiền |
| Hàm Data Augmentation (`augment_image`) | Kim Cương | Thanh Hiền |
| Mô hình CNN cải tiến (`improved.keras`) | Thanh Hiền | Kim Cương |
| Kịch bản và bộ ảnh kiểm tra độ bền vững | Thanh Hiền | Kim Cương |
| Kết quả đánh giá (`metrics.csv`, `predictions.csv`) | Kim Cương | Thanh Hiền |
| Báo cáo tổng hợp cần rà soát hình thức | Thanh Hiền | Kim Cương |

## IV. Timeline thực hiện trong 4 tuần

| Thời gian | Kim Cương (SV1) | Minh Hiếu (SV2) | Thanh Hiền (SV3) | Mốc chung |
| :--- | :--- | :--- | :--- | :--- |
| Tuần 1 | Phân tích ảnh, pipeline, tiền xử lý MNIST | Dataset, phân chia dữ liệu, CNN cơ bản | Đề cương báo cáo, khung giao diện demo | Cả nhóm chạy khớp 10 ảnh mẫu |
| Tuần 2 | Tiền xử lý ảnh ngoài, Augmentation, đánh giá baseline | Phân tích lỗi baseline, khảo sát ảnh thực tế | Cải tiến CNN (V1 đến V3), tích hợp demo | Chọn giả thuyết cải tiến từ lỗi thực tế |
| Tuần 3 | Đánh giá thống nhất các mô hình và tổng hợp số liệu | Confusion Matrix, trực quan hóa, phân tích lỗi | Hoàn thiện CNN cải tiến, kiểm tra độ bền | Khóa bảng số liệu (`run_id`) vào N6 |
| Tuần 4 | Hoàn thiện hình thức báo cáo và nhật ký | Chuẩn hóa hình ảnh và tài liệu tham khảo IEEE | Tổng hợp báo cáo, hoàn thiện demo | Tổng duyệt, chạy thử trên máy khác |

Chi tiết các mốc bàn giao và cách kiểm tra từng mốc xem tại [docs/ban-giao.md](ban-giao.md).

## V. Việc nhóm cần thực hiện ngay trong buổi đầu tiên

### Minh Hiếu (SV2)
- [x] Tạo repository GitHub chung và đẩy bộ khung thư mục lên nhánh `main` và `develop`.
- [x] Cài đặt môi trường Python hoặc Docker, kiểm tra chạy `pytest -v`.
- [x] Triển khai `src/data/dataset.py` và lưu chỉ số chia tập vào `data/splits/`.
- [ ] Gửi 10 ảnh mẫu (mỗi lớp một ảnh) cho Kim Cương và Thanh Hiền.

### Kim Cương (SV1)
- [ ] Nghiên cứu đặc điểm ảnh MNIST và so sánh với ảnh chữ viết trên giấy.
- [ ] Tìm hiểu các phương pháp tiền xử lý ảnh phù hợp theo giáo trình.
- [ ] Thiết kế sơ đồ pipeline tổng thể (`docs/diagrams/pipeline-tong-the.drawio`).
- [ ] Chốt đầu vào và đầu ra hàm tiền xử lý trong `src/data/preprocessing.py`.
- [ ] Chuẩn bị mẫu trình bày báo cáo chung cho cả nhóm.

### Thanh Hiền (SV3)
- [ ] Xây dựng đề cương báo cáo 8 chương trong `members/LeNguyenThanhHien/docs/03-de-cuong.md`.
- [ ] Tìm hiểu các phương pháp cải tiến CNN (Dropout, Batch Normalization, Augmentation).
- [ ] Nghiên cứu Streamlit, `st.camera_input` và `streamlit-drawable-canvas`, thiết kế khung giao diện demo.
- [ ] Chuẩn bị kịch bản đánh giá độ bền vững (xoay, nhiễu, mờ, lệch vị trí).
