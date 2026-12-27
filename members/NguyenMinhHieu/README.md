# Nguyễn Minh Hiếu (24110211, SV2, 115 điểm)

Phụ trách dữ liệu, mô hình CNN cơ bản và phân tích kết quả.

[Nhật ký tiến độ cá nhân](worklog.md) | [Phân công tổng quan](../../docs/phan-cong.md) | [Quy ước kỹ thuật](../../docs/quy-uoc-ky-thuat.md) | [Mốc bàn giao](../../docs/ban-giao.md) | [Bảng tiến độ chung](../../docs/tien-do.csv) | [Nội quy dự án](../../CONTRIBUTING.md)

Phần này cần triển khai sớm nhất vì cả Kim Cương và Thanh Hiền đều dùng tập chia cố định và mô hình CNN cơ bản của Minh Hiếu. Mã nguồn đặt tại `src/` theo module; tài liệu và nhật ký cá nhân đặt tại thư mục này.

## Phạm vi tệp phụ trách

- Mã nguồn:
  - `src/data/external.py` kiểm tra [ảnh thực tế](../../data/README.md#ảnh-viết-tay-của-nhóm).
  - `src/data/image_input.py` đọc ảnh và thống nhất thứ tự kênh màu trước tiền xử lý.
  - `src/data/mnist_csv.py` tải và kiểm tra CSV Kaggle, quản lý tệp đệm.
  - `src/data/splits.py` chia phân tầng 60.000 ảnh thành 54.000 ảnh train và 6.000 ảnh validation, kiểm tra chỉ số và thống kê đã lưu.
  - `src/data/dataset.py` ghép ảnh với nhãn và mã mẫu, giữ nguyên 10.000 ảnh test, xuất ảnh mẫu và đọc ảnh của nhóm.
  - `src/models/baseline_model.py`: kiến trúc CNN cơ bản (V0)
  - `src/training/train_baseline.py`: huấn luyện CNN cơ bản và lưu `models/baseline/baseline.keras`
  - `src/evaluation/error_analysis.py`: phân tích lỗi, Confusion Matrix `10 x 10`
  - `src/evaluation/visualize.py`: trực quan hóa dữ liệu, đường học, Feature Map và chuẩn hóa biểu đồ báo cáo
- Kiểm thử tự động gồm `tests/test_dataset_baseline.py`, `tests/test_mnist_csv.py`, `tests/test_external.py` và `tests/test_image_input.py`.
- Tài liệu và nhật ký cá nhân: `docs/01-phan-tich-loi.md`, `docs/02-nguon.md`, `worklog.md`
- Thư mục quản lý: `data/`, `models/baseline/`, `results/analysis/`, `results/figures/`

## Danh sách nhiệm vụ chi tiết

### 2.1 Bàn giao dữ liệu trước tiên (20 điểm)

Đọc MNIST, kiểm tra nhãn 0 đến 9. Chia phân tầng 60.000 ảnh thành 54.000 train và 6.000 validation với `SEED = 42`. Giữ 10.000 test chính thức. Lưu chỉ số phân chia vào `data/splits/`. T2 N7 nhận và kiểm tra ảnh ngoài trong `data/external/manifest.csv`.

- [ ] Hạn: T1 N2 (gửi Cương và Hiền)
- Sản phẩm: `src/data/dataset.py`, `data/splits/`, `tests/test_dataset_baseline.py`
- Nghiệm thu: giao 10 ảnh mẫu có nhãn, mỗi lớp một ảnh; hai bạn tải lại đúng mã mẫu, không giao nhau giữa các tập.

### 1.3 Xây dựng và giải thích CNN cơ bản (30 điểm)

Xây dựng kiến trúc CNN cơ bản: `Input (28x28x1) -> Conv2D(32, 3x3, ReLU) -> MaxPooling2D(2x2) -> Conv2D(64, 3x3, ReLU) -> MaxPooling2D(2x2) -> Flatten -> Dense(128, ReLU) -> Dense(10, Softmax)`. Ghi kích thước trung gian, số tham số, hàm mất mát và cấu hình học. Gọi tiền xử lý của Cương (`src.data.preprocessing.preprocess_mnist`).

- [ ] Hạn: T1 N7 (gửi Cương và Hiền)
- Sản phẩm: `src/models/baseline_model.py`, `src/training/train_baseline.py`, `models/baseline/baseline.keras`
- Nghiệm thu: tải lại mô hình, dự đoán cùng nhãn trên 10 ảnh mẫu như trước khi lưu; bàn giao lịch sử huấn luyện và cấu hình.

### 2.3 Phân tích lỗi và ma trận nhầm lẫn (20 điểm)

T2 N3 gửi các lỗi validation cho Hiền chọn cải tiến và Cương kiểm tra ảnh. Sau đánh giá cuối, so sánh hai ma trận `10 x 10` và truy ngược ảnh đúng, sai theo `sample_id`.

- [ ] Hạn: T4 N1 (gửi Cương và Hiền)
- Sản phẩm: `src/evaluation/error_analysis.py`, `members/NguyenMinhHieu/docs/01-phan-tich-loi.md`, `results/analysis/`
- Nghiệm thu: hàng là nhãn thật, cột là dự đoán; tổng ô khớp số ảnh; dẫn ví dụ cho cặp hay nhầm và ghi rõ đâu là nguyên nhân giả định.

### 3.3 Chuẩn hóa hình, sơ đồ và bảng biểu (25 điểm)

Nhận ảnh xử lý từ Cương và kết quả cải tiến từ Hiền. Vẽ phân bố dữ liệu, kiến trúc, đường học (Accuracy/Loss), Feature Map, ma trận nhầm lẫn, bảng so sánh. Dùng cùng thang đo khi đối chiếu.

- [ ] Hạn: T4 N3 (gửi Hiền và Cương)
- Sản phẩm: `src/evaluation/visualize.py`, `results/figures/`
- Nghiệm thu: có chú thích, tên trục, đơn vị, mã thí nghiệm (`run_id`) và nguồn cho từng hình; số liệu khớp bảng của Cương.

### 3.4 Tập hợp và đối chiếu nguồn (20 điểm)

Ghi nguồn MNIST, CNN, kỹ thuật xử lý ảnh và phương pháp cải tiến ngay khi sử dụng. Nhận nguồn của từng bạn, chuẩn hóa theo quy cách IEEE.

- [ ] Hạn: T4 N3 (gửi Hiền và Cương)
- Sản phẩm: `members/NguyenMinhHieu/docs/02-nguon.md`, `docs/tai-lieu-tham-khao.md`
- Nghiệm thu: mọi trích dẫn tra được đúng tài liệu; ghi rõ hình tự tạo và hình tham khảo.

## Đầu mục cần bàn giao

| Người nhận | Sản phẩm bàn giao |
| --- | --- |
| Kim Cương | Dataset và 10 ảnh mẫu để khảo sát |
| Kim Cương | Mô hình CNN cơ bản (`baseline.keras`) để đánh giá |
| Thanh Hiền | Dataset và quy tắc phân chia (`data/splits/`) |
| Thanh Hiền | Source code và mô hình CNN cơ bản |
| Thanh Hiền | Phân tích các lỗi nhận dạng cần cải tiến |
| Cả nhóm | Biểu đồ, hình ảnh (`results/figures/`) và tài liệu tham khảo (`docs/tai-lieu-tham-khao.md`) |
