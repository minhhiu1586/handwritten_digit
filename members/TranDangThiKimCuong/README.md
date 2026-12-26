# Trần Đặng Thị Kim Cương (24110173, SV1, 105 điểm)

Phụ trách xử lý ảnh và đánh giá thực nghiệm.

[Nhật ký tiến độ cá nhân](worklog.md) | [Phân công tổng quan](../../docs/phan-cong.md) | [Quy ước kỹ thuật](../../docs/quy-uoc-ky-thuat.md) | [Mốc bàn giao](../../docs/ban-giao.md) | [Bảng tiến độ chung](../../docs/tien-do.csv) | [Nội quy dự án](../../CONTRIBUTING.md)

Ghi chú: `T` là tuần, `N` là ngày trong tuần kể từ khi bắt đầu. Mã nguồn đặt tập trung trong `src/` theo module; tài liệu nghiên cứu và nhật ký cá nhân đặt tại thư mục này (`docs/` và `worklog.md`).

## Phạm vi tệp phụ trách

- Mã nguồn:
  - `src/data/preprocessing.py`: tiền xử lý ảnh MNIST và ảnh viết tay thực tế
  - `src/data/augmentation.py`: tăng cường dữ liệu (Data Augmentation) cho tập train
  - `src/evaluation/evaluate.py`: đánh giá thống nhất các mô hình và xuất `metrics.csv`, `predictions.csv`
- Kiểm thử tự động: `tests/test_preprocessing.py`
- Tài liệu và nhật ký cá nhân: `docs/01-khao-sat.md`, `docs/02-nhat-ky.md`, `docs/03-ra-soat.md`, `worklog.md`
- Thư mục kết quả: `results/runs/`

## Danh sách nhiệm vụ chi tiết

### 1.1 Khảo sát ảnh và thiết kế quy trình (20 điểm)

Nhận ảnh mẫu từ Hiếu. So sánh MNIST với chữ trên giấy theo nền, độ dày nét, độ lệch tâm và histogram. Vẽ hai nhánh đầu vào cùng đi đến CNN.

- [ ] Hạn: T1 N3 (gửi Hiếu và Hiền)
- Sản phẩm: `members/TranDangThiKimCuong/docs/01-khao-sat.md`
- Nghiệm thu: có ảnh minh họa đủ 10 lớp, sơ đồ ghi rõ bước nào chỉ áp dụng cho ảnh ngoài.

### 1.2 Tiền xử lý và tăng cường ảnh (20 điểm)

Giao bản MNIST vào T1 N4. Với ảnh ngoài, cài đặt chuyển ảnh xám, lọc nhiễu Gaussian, phân ngưỡng Otsu hoặc Adaptive, đảo màu nền và nét chữ, cắt vùng chữ số giữ tỷ lệ kèm thêm viền, căn giữa, đưa về `28 x 28` và chuẩn hóa pixel. Cài xoay, dịch chuyển, thay đổi tỷ lệ nhẹ cho tập train.

- [ ] Hạn: T2 N2 (gửi Hiếu và Hiền)
- Sản phẩm: `src/data/preprocessing.py`, `src/data/augmentation.py`, `tests/test_preprocessing.py`
- Nghiệm thu: kiểm tra ảnh trắng, ảnh lệch và ảnh giấy; đầu ra đúng dạng `float32 (N, 28, 28, 1)` trong `[0, 1]`, không chia 255 hai lần; lưu hình trước và sau từng bước.

### 2.2 Đánh giá bằng cùng một chương trình (25 điểm)

T2 N2 xuất dự đoán validation cho Hiếu. Khi đã chốt mô hình, đo Accuracy, Precision, Recall, F1-score theo từng lớp (0 đến 9) và macro, thời gian dự đoán (`ms_per_image`). Tách riêng từng bộ ảnh và điều kiện.

- [ ] Hạn: T3 N6 (gửi Hiếu và Hiền)
- Sản phẩm: `src/evaluation/evaluate.py`, `results/runs/<run_id>/metrics.csv`, `results/runs/<run_id>/predictions.csv`
- Nghiệm thu: mỗi ảnh có mã `sample_id` và nhãn thật; số dòng dự đoán bằng số mẫu của mỗi điều kiện; tính lại accuracy từ `predictions.csv` cho cùng kết quả.

### 3.2 Ghi lại quá trình lựa chọn giải pháp (20 điểm)

Ghi nhật ký từ tuần 1. Nêu giả thuyết, cấu hình gốc, yếu tố thay đổi, kết quả validation và quyết định của nhóm. Ghi cả phương án kém hiệu quả nếu có.

- [ ] Hạn: T4 N2 (gửi Hiền)
- Sản phẩm: `members/TranDangThiKimCuong/docs/02-nhat-ky.md`
- Nghiệm thu: mỗi nhận xét dẫn đến mã lần chạy (`run_id`) hoặc hình minh họa; phân biệt thử nghiệm thăm dò và đánh giá cuối.

### 3.5 Rà soát hình thức và tính học thuật (20 điểm)

Chốt mẫu trình bày từ tuần 1. Nhận bản ghép của Hiền, rà thuật ngữ, mục lục, số hình, đơn vị, công thức và đối chiếu nguồn cùng Hiếu.

- [ ] Hạn: T4 N6 (gửi cả nhóm)
- Sản phẩm: `members/TranDangThiKimCuong/docs/03-ra-soat.md`, `docs/doi-chieu-yeu-cau.md`
- Nghiệm thu: mọi hình và bảng được nhắc trong bài; các số liệu khớp tệp gốc, trích dẫn khớp danh mục IEEE.

## Đầu mục cần bàn giao

| Người nhận | Sản phẩm bàn giao |
| --- | --- |
| Minh Hiếu | Hàm tiền xử lý MNIST (`preprocess_mnist`) |
| Minh Hiếu | Tệp dự đoán chi tiết (`predictions.csv`) để phân tích lỗi |
| Thanh Hiền | Hàm xử lý ảnh tải lên từ giao diện (`preprocess_external_image`) |
| Thanh Hiền | Hàm Data Augmentation (`augment_image`) |
| Thanh Hiền | Bảng số liệu so sánh mô hình (`metrics.csv`) |
| Cả nhóm | Pipeline và hình ảnh minh họa quá trình xử lý |
