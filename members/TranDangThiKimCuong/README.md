# Trần Đặng Thị Kim Cương · SV1 · 105 điểm

**Vai trò:** Phụ trách xử lý ảnh và đánh giá thực nghiệm

[Nhật ký tiến độ cá nhân](worklog.md) · [Phân công tổng quan](../../docs/phan-cong.md) · [Quy ước kỹ thuật](../../docs/quy-uoc-ky-thuat.md) · [Mốc bàn giao](../../docs/ban-giao.md) · [Bảng tiến độ chung](../../docs/tien-do.csv) · [Nội quy dự án](../../CONTRIBUTING.md)

> **Lưu ý:** `T` là tuần, `N` là ngày trong tuần kể từ khi bắt đầu. Mã nguồn được đặt tập trung trong `src/` theo module; tài liệu nghiên cứu và nhật ký cá nhân đặt tại thư mục này (`docs/` và `worklog.md`).

## Phạm vi tệp phụ trách

- **Mã nguồn:**
  - `src/data/preprocessing.py` — Tiền xử lý ảnh MNIST và ảnh viết tay thực tế
  - `src/data/augmentation.py` — Tăng cường dữ liệu (Data Augmentation) cho tập train
  - `src/evaluation/evaluate.py` — Đánh giá thống nhất các mô hình và xuất `metrics.csv`, `predictions.csv`
- **Kiểm thử tự động:** `tests/test_preprocessing.py`
- **Tài liệu & nhật ký cá nhân:** `docs/01-khao-sat.md`, `docs/02-nhat-ky.md`, `docs/03-ra-soat.md`, `worklog.md`
- **Thư mục kết quả:** `results/runs/`

## Danh sách nhiệm vụ chi tiết

### 1.1 · Khảo sát ảnh và thiết kế quy trình (20 điểm)

Nhận ảnh mẫu từ Hiếu. So sánh MNIST với chữ trên giấy theo nền, độ dày nét, độ lệch tâm và histogram. Vẽ hai nhánh đầu vào cùng đi đến CNN.

- [ ] **Hạn:** T1 · N3 — gửi Hiếu và Hiền
- **Sản phẩm:** `members/TranDangThiKimCuong/docs/01-khao-sat.md`
- **Nghiệm thu:** Có ảnh minh họa đủ 10 lớp, sơ đồ ghi rõ bước nào chỉ áp dụng cho ảnh ngoài.

### 1.2 · Tiền xử lý và tăng cường ảnh (20 điểm)

Giao bản MNIST vào T1 · N4. Với ảnh ngoài, cài đặt chuyển ảnh xám, lọc nhiễu Gaussian, phân ngưỡng Otsu/Adaptive, đảo màu nền và nét chữ, cắt vùng chữ số giữ tỷ lệ + thêm viền, căn giữa, đưa về 28×28 và chuẩn hóa pixel. Cài xoay, dịch chuyển, thay đổi tỷ lệ nhẹ cho tập train.

- [ ] **Hạn:** T2 · N2 — gửi Hiếu và Hiền
- **Sản phẩm:** `src/data/preprocessing.py` · `src/data/augmentation.py` · `tests/test_preprocessing.py`
- **Nghiệm thu:** Kiểm tra ảnh trắng, ảnh lệch và ảnh giấy. Đầu ra đúng dạng `float32 (N, 28, 28, 1)` trong `[0, 1]`, không chia 255 hai lần. Lưu hình trước và sau từng bước.

### 2.2 · Đánh giá bằng cùng một chương trình (25 điểm)

T2 · N2 xuất dự đoán validation cho Hiếu. Khi đã chốt mô hình, đo Accuracy, Precision, Recall, F1-score theo từng lớp (0–9) và macro, thời gian dự đoán (`ms_per_image`). Tách riêng từng bộ ảnh và điều kiện.

- [ ] **Hạn:** T3 · N6 — gửi Hiếu và Hiền
- **Sản phẩm:** `src/evaluation/evaluate.py` · `results/runs/<run_id>/metrics.csv` · `results/runs/<run_id>/predictions.csv`
- **Nghiệm thu:** Mỗi ảnh có mã `sample_id` và nhãn thật. Số dòng dự đoán bằng số mẫu của mỗi điều kiện. Tính lại accuracy từ `predictions.csv` cho cùng kết quả.

### 3.2 · Ghi lại quá trình lựa chọn giải pháp (20 điểm)

Ghi nhật ký từ tuần 1. Nêu giả thuyết, cấu hình gốc, yếu tố thay đổi, kết quả validation và quyết định của nhóm. Ghi cả phương án kém hiệu quả nếu có.

- [ ] **Hạn:** T4 · N2 — gửi Hiền
- **Sản phẩm:** `members/TranDangThiKimCuong/docs/02-nhat-ky.md`
- **Nghiệm thu:** Mỗi nhận xét dẫn đến mã lần chạy (`run_id`) hoặc hình minh họa. Phân biệt thử nghiệm thăm dò và đánh giá cuối.

### 3.5 · Rà soát hình thức và tính học thuật (20 điểm)

Chốt mẫu trình bày từ tuần 1. Nhận bản ghép của Hiền, rà thuật ngữ, mục lục, số hình, đơn vị, công thức và đối chiếu nguồn cùng Hiếu.

- [ ] **Hạn:** T4 · N6 — gửi Cả nhóm
- **Sản phẩm:** `members/TranDangThiKimCuong/docs/03-ra-soat.md` · `reports/`
- **Nghiệm thu:** Mọi hình và bảng được nhắc trong bài. Các số liệu khớp tệp gốc, trích dẫn khớp danh mục.

## Đầu mục cần bàn giao

| Người nhận | Sản phẩm bàn giao |
| --- | --- |
| Minh Hiếu | Hàm tiền xử lý MNIST (`preprocess_mnist`) |
| Minh Hiếu | Tệp dự đoán chi tiết (`predictions.csv`) để phân tích lỗi |
| Thanh Hiền | Hàm xử lý ảnh tải lên từ giao diện (`preprocess_external_image`) |
| Thanh Hiền | Hàm Data Augmentation (`augment_image`) |
| Thanh Hiền | Bảng số liệu so sánh mô hình (`metrics.csv`) |
| Cả nhóm | Pipeline và hình ảnh minh họa quá trình xử lý |
