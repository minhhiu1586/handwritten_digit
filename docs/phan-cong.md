# Phân công nhiệm vụ và Kế hoạch triển khai (4 tuần)

**Môn học:** Xử lý ảnh (Digital Image Processing)  
**Đề tài 21:** Nhận dạng chữ số viết tay (Handwritten Digit Recognition — MNIST, mở rộng phân tích EMNIST Letters)

---

## I. Phân công tổng thể

| Thành viên | Vai trò | Nội dung chính | Điểm |
| --- | :---: | --- | :---: |
| Trần Đặng Thị Kim Cương | SV1 | Xử lý ảnh và đánh giá thực nghiệm | 105 |
| Nguyễn Minh Hiếu | SV2 | Dữ liệu, mô hình CNN cơ bản và phân tích kết quả | 115 |
| Lê Nguyễn Thanh Hiền | SV3 | Cải tiến mô hình, demo và tích hợp hệ thống | 110 |
| **Tổng cộng** | | **15 tiêu chí chấm điểm** | **330** |

---

## II. Bảng phân công chi tiết 15 tiêu chí

### 1. Trần Đặng Thị Kim Cương — SV1 (105 điểm)

| Mục | Công việc | Sản phẩm | Điểm | Hạn |
| :---: | --- | --- | :---: | :---: |
| 1.1 | Phân tích bài toán, khảo sát ảnh, Histogram, xây dựng pipeline | `members/TranDangThiKimCuong/docs/01-khao-sat.md` | 20 | T1 · N3 |
| 1.2 | Cài đặt tiền xử lý (MNIST & ảnh thực tế) và tăng cường ảnh | `src/data/preprocessing.py`, `src/data/augmentation.py` | 20 | T2 · N2 |
| 2.2 | Đo lường, thu thập kết quả các mô hình bằng cùng một chương trình | `src/evaluation/evaluate.py`, `results/runs/` | 25 | T3 · N6 |
| 3.2 | Ghi lại quá trình khảo sát, lựa chọn và đánh giá giải pháp | `members/TranDangThiKimCuong/docs/02-nhat-ky.md` | 20 | T4 · N2 |
| 3.5 | Chuẩn hóa hình thức, kiểm tra tính học thuật báo cáo | `members/TranDangThiKimCuong/docs/03-ra-soat.md`, `reports/` | 20 | T4 · N6 |

### 2. Nguyễn Minh Hiếu — SV2 (115 điểm)

> **Ưu tiên triển khai sớm nhất** vì cả Kim Cương và Thanh Hiền đều sử dụng bộ dữ liệu chia cố định và mô hình CNN cơ bản của Minh Hiếu.

| Mục | Công việc | Sản phẩm | Điểm | Hạn |
| :---: | --- | --- | :---: | :---: |
| 2.1 | Chuẩn bị dữ liệu MNIST (`54.000 / 6.000 / 10.000`), kiểm tra nhãn, chia tập cố định | `src/data/dataset.py`, `data/splits/` | 20 | T1 · N2 |
| 1.3 | Xây dựng CNN cơ bản (V0), giải thích kiến trúc và tham số | `src/models/baseline_model.py`, `src/training/train_baseline.py`, `models/baseline/baseline.keras` | 30 | T1 · N7 |
| 2.3 | Phân tích kết quả đúng/sai và ma trận nhầm lẫn 10×10 | `src/evaluation/error_analysis.py`, `members/NguyenMinhHieu/docs/01-phan-tich-loi.md` | 20 | T4 · N1 |
| 3.3 | Tổng hợp hình ảnh, sơ đồ, biểu đồ và bảng biểu chuẩn hóa | `src/evaluation/visualize.py`, `reports/figures/` | 25 | T4 · N3 |
| 3.4 | Quản lý nguồn tài liệu và trích dẫn (IEEE/APA) | `members/NguyenMinhHieu/docs/02-nguon.md`, `reports/references.md` | 20 | T4 · N3 |

### 3. Lê Nguyễn Thanh Hiền — SV3 (110 điểm)

| Mục | Công việc | Sản phẩm | Điểm | Hạn |
| :---: | --- | --- | :---: | :---: |
| 1.4 | Đề xuất và triển khai cải tiến CNN (V1: Dropout, V2: +BN, V3: +Augmentation) | `src/models/improved_model.py`, `src/training/train_improved.py`, `models/improved/improved.keras` | 20 | T3 · N2 |
| 1.5 | Xây dựng giao diện demo Streamlit (tải ảnh, vẽ trực tiếp, ảnh trung gian, xác suất 10 lớp) | `src/app/streamlit_app.py`, `src/app/predict.py` | 20 | T3 · N3 |
| 2.4 | So sánh trực tiếp mô hình cải tiến với baseline | `src/evaluation/compare.py`, `members/LeNguyenThanhHien/docs/01-so-sanh.md` | 20 | T4 · N1 |
| 2.5 | Đánh giá độ bền vững (xoay, nhiễu, mờ, lệch vị trí, ảnh thật) và mở rộng EMNIST | `src/evaluation/robustness.py`, `members/LeNguyenThanhHien/docs/02-do-ben.md` | 25 | T4 · N2 |
| 3.1 | Tổng hợp, kiểm tra đầy đủ nội dung báo cáo và đối chiếu 15 tiêu chí | `members/LeNguyenThanhHien/docs/03-de-cuong.md`, `reports/doi-chieu.md` | 25 | T4 · N4 |

---

## III. Các điểm bắt buộc trao đổi giữa ba thành viên

### 1. Kim Cương ↔ Minh Hiếu

| Nội dung | Người cung cấp | Người sử dụng |
| --- | --- | --- |
| Dữ liệu gốc & chỉ số chia tập | Minh Hiếu | Kim Cương |
| Hàm tiền xử lý MNIST | Kim Cương | Minh Hiếu |
| Mô hình CNN cơ bản (`baseline.keras`) | Minh Hiếu | Kim Cương |
| Tệp dự đoán chi tiết (`predictions.csv`) | Kim Cương | Minh Hiếu |
| Phân tích lỗi nhận dạng | Minh Hiếu | Kim Cương |
| Hình ảnh minh họa quá trình xử lý | Kim Cương | Minh Hiếu |

### 2. Minh Hiếu ↔ Thanh Hiền

| Nội dung | Người cung cấp | Người sử dụng |
| --- | --- | --- |
| Dataset & chỉ số chia tập cố định (`data/splits/`) | Minh Hiếu | Thanh Hiền |
| Kiến trúc CNN gốc (V0) & cấu hình huấn luyện | Minh Hiếu | Thanh Hiền |
| Phân tích lỗi baseline để chọn giả thuyết cải tiến | Minh Hiếu | Thanh Hiền |
| Kiến trúc & lịch sử huấn luyện CNN cải tiến | Thanh Hiền | Minh Hiếu |

### 3. Thanh Hiền ↔ Kim Cương

| Nội dung | Người cung cấp | Người sử dụng |
| --- | --- | --- |
| Tiền xử lý ảnh giao diện (`preprocess_external_image`) | Kim Cương | Thanh Hiền |
| Hàm Data Augmentation (`augment_image`) | Kim Cương | Thanh Hiền |
| Mô hình cải tiến (`improved.keras`) | Thanh Hiền | Kim Cương |
| Bộ ảnh biến đổi cố định kiểm tra độ bền | Thanh Hiền | Kim Cương |
| Kết quả đánh giá (`metrics.csv`, `predictions.csv`) | Kim Cương | Thanh Hiền |
| Báo cáo tổng hợp cần rà soát hình thức | Thanh Hiền | Kim Cương |

---

## IV. Timeline thực hiện trong 4 tuần

| Thời gian | Kim Cương (SV1) | Minh Hiếu (SV2) | Thanh Hiền (SV3) | Mốc chung |
| --- | --- | --- | --- | --- |
| **Tuần 1** | Phân tích ảnh, pipeline, tiền xử lý MNIST (N3, N4) | Dataset, chia tập cố định (N2), CNN cơ bản (N7) | Đề cương báo cáo (N3), khung giao diện Streamlit | Cả nhóm chạy khớp trên 10 ảnh mẫu |
| **Tuần 2** | Tiền xử lý ảnh ngoài, Augmentation (N2), đánh giá validation | Phân tích lỗi baseline (N3), khảo sát ảnh thực tế (N7) | Cải tiến CNN (V1–V3), tích hợp demo | Chọn giả thuyết cải tiến từ lỗi thực tế |
| **Tuần 3** | Đánh giá thống nhất các mô hình và tổng hợp số liệu (N6) | Xác nhận mã mẫu, đối chiếu thống kê và phân tích lỗi | Chốt CNN cải tiến (N2), giao bộ ảnh độ bền & demo (N3) | Khóa bảng số liệu (`run_id`) vào N6 |
| **Tuần 4** | Nhật ký (N2), hoàn thiện hình thức báo cáo (N6) | Phân tích lỗi (N1), hình ảnh & nguồn tham khảo (N3) | So sánh (N1), độ bền (N2), tổng hợp báo cáo (N4) | Tổng duyệt, test demo trên máy khác (N7) |

Xem bảng mốc bàn giao và tiêu chí kiểm tra cụ thể tại [docs/ban-giao.md](ban-giao.md).

---

## V. Danh sách việc cần làm ngay trong buổi đầu tiên

### Minh Hiếu (SV2)
- [ ] Khởi tạo repository GitHub chung và đẩy bộ khung thư mục lên nhánh `main` và `develop`.
- [ ] Cài đặt môi trường Python/Docker kiểm tra chạy `pytest -v`.
- [ ] Triển khai `src/data/dataset.py` và sinh `data/splits/`.
- [ ] Gửi 10 ảnh mẫu (đủ lớp 0–9) cho Kim Cương và Thanh Hiền.

### Kim Cương (SV1)
- [ ] Nghiên cứu đặc điểm ảnh MNIST và so sánh với ảnh chữ viết trên giấy.
- [ ] Thiết kế sơ đồ pipeline xử lý ảnh (hai nhánh MNIST và ảnh ngoài).
- [ ] Chốt đầu vào/đầu ra hàm tiền xử lý trong `src/data/preprocessing.py`.
- [ ] Chuẩn bị mẫu trình bày báo cáo chung.

### Thanh Hiền (SV3)
- [ ] Xây dựng đề cương báo cáo trong `members/LeNguyenThanhHien/docs/03-de-cuong.md`.
- [ ] Tìm hiểu các phương án cải tiến CNN (Dropout, Batch Normalization, Augmentation).
- [ ] Nghiên cứu Streamlit và `streamlit-drawable-canvas`, dựng khung `src/app/streamlit_app.py`.
- [ ] Chuẩn bị kịch bản đánh giá độ bền vững (xoay, nhiễu, mờ, lệch vị trí).
