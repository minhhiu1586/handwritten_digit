# Lê Nguyễn Thanh Hiền (24110210, SV3, 110 điểm)

Phụ trách cải tiến mô hình, giao diện demo và tích hợp hệ thống.

[Nhật ký tiến độ cá nhân](worklog.md) | [Phân công tổng quan](../../docs/phan-cong.md) | [Quy ước kỹ thuật](../../docs/quy-uoc-ky-thuat.md) | [Mốc bàn giao](../../docs/ban-giao.md) | [Bảng tiến độ chung](../../docs/tien-do.csv) | [Nội quy dự án](../../CONTRIBUTING.md)

Ghi chú: `T` là tuần, `N` là ngày trong tuần kể từ khi bắt đầu. Mã nguồn đặt tập trung trong `src/` theo module; tài liệu nghiên cứu và nhật ký cá nhân đặt tại thư mục này (`docs/` và `worklog.md`).

## Phạm vi tệp phụ trách

- Mã nguồn:
  - `src/models/improved_model.py`: kiến trúc CNN cải tiến (V1 Dropout, V2 BatchNorm, V3 Data Augmentation)
  - `src/training/train_improved.py`: huấn luyện và chọn phiên bản tốt nhất trên validation (`models/improved/improved.keras`)
  - `src/evaluation/compare.py`: so sánh trực tiếp CNN cải tiến với CNN cơ bản
  - `src/evaluation/robustness.py`: đánh giá độ bền vững (xoay, nhiễu, mờ, lệch vị trí, ảnh thực tế) và phân tích mở rộng EMNIST Letters
  - `src/app/predict.py`: hàm dự đoán chữ số gọi tiền xử lý ảnh ngoài của Kim Cương
  - `src/app/streamlit_app.py`: giao diện demo Streamlit (tải ảnh, chụp camera, vẽ trực tiếp, hiển thị ảnh trung gian, chọn mô hình, biểu đồ xác suất 10 lớp)
- Kiểm thử tự động: `tests/test_improved_predict.py`
- Tài liệu và nhật ký cá nhân: `docs/01-so-sanh.md`, `docs/02-do-ben.md`, `docs/03-de-cuong.md`, `worklog.md`
- Thư mục quản lý: `models/improved/`, `results/comparisons/`, `results/demo/`, tổng hợp `docs/doi-chieu-yeu-cau.md`

## Danh sách nhiệm vụ chi tiết

### 1.4 Triển khai và chọn phương án cải tiến (20 điểm)

Chạy lại bản CNN cơ bản của Hiếu (V0). Dựa vào lỗi validation, thử lần lượt V1 (Dropout), V2 (Batch Normalization) và V3 (Data Augmentation của Cương). Giữ điều kiện còn lại ổn định.

- [ ] Hạn: T3 N2 (gửi Cương và Hiếu)
- Sản phẩm: `src/models/improved_model.py`, `src/training/train_improved.py`, `models/improved/improved.keras`
- Nghiệm thu: có bảng thay đổi từng phiên bản, cấu hình và đường học; chọn theo validation trước khi mở test, kể cả khi cải tiến không tăng điểm.

### 1.5 Tích hợp demo nhận dạng một chữ số (20 điểm)

Tuần 1 dựng giao diện, tuần 2 ghép CNN cơ bản. Cho phép tải ảnh, chụp camera (`st.camera_input`) và vẽ trực tiếp (`streamlit-drawable-canvas`), xem ảnh gốc và ảnh trung gian sau xử lý, chọn mô hình (cơ bản hoặc cải tiến), hiển thị dự đoán và biểu đồ xác suất 10 lớp.

- [ ] Hạn: T3 N3 (gửi cả nhóm)
- Sản phẩm: `src/app/streamlit_app.py`, `src/app/predict.py`, `tests/test_improved_predict.py`
- Nghiệm thu: ảnh trống có thông báo rõ ràng; cùng ảnh, cùng mô hình cho cùng nhãn với chương trình đánh giá; kiểm tra lại trên máy khác ở tuần 4 (hoặc bằng `docker compose up`).

### 2.4 So sánh trực tiếp với CNN cơ bản (20 điểm)

Đọc kết quả do Cương xuất. Ghép theo cùng tập và điều kiện. So sánh Accuracy, Macro F1-score, thời gian dự đoán, dung lượng mô hình và khả năng nhận dạng ảnh thực tế.

- [ ] Hạn: T4 N1 (gửi Hiếu và Cương)
- Sản phẩm: `src/evaluation/compare.py`, `members/LeNguyenThanhHien/docs/01-so-sanh.md`, `results/comparisons/`
- Nghiệm thu: chênh lệch accuracy tính bằng điểm phần trăm; ghi thiết bị và số mẫu, nêu cụ thể trường hợp cải thiện hoặc giảm.

### 2.5 Đo độ bền vững và đánh giá khả năng mở rộng (25 điểm)

T3 N3 giao bộ ảnh biến đổi cố định cho Cương. So hai mô hình khi xoay, mờ, nhiễu, lệch vị trí và trên ảnh viết tay thực tế. Phân tích yêu cầu kỹ thuật khi mở rộng sang EMNIST Letters (26 lớp).

- [ ] Hạn: T4 N2 (gửi Cương và Hiếu)
- Sản phẩm: `src/evaluation/robustness.py`, `members/LeNguyenThanhHien/docs/02-do-ben.md`
- Nghiệm thu: hai mô hình nhận cùng ảnh biến đổi; báo cáo mức giảm so với ảnh sạch, giới hạn của ảnh do ba người viết và thay đổi cần thiết cho 26 lớp.

### 3.1 Tổng hợp nội dung báo cáo (25 điểm)

Gửi đề cương T1 N3. Nhận bản thảo từng người, ghép các phần từ phân tích đến demo, kết luận và hướng phát triển. Lập bảng đối chiếu 15 tiêu chí.

- [ ] Hạn: T4 N4 (gửi Cương rà soát, cả nhóm duyệt)
- Sản phẩm: `members/LeNguyenThanhHien/docs/03-de-cuong.md`, `docs/doi-chieu-yeu-cau.md`
- Nghiệm thu: mỗi tiêu chí gắn với mục báo cáo và minh chứng cụ thể; cả nhóm chạy thử demo, đối chiếu bản cuối vào T4 N7.

## Đầu mục cần bàn giao

| Người nhận | Sản phẩm bàn giao |
| --- | --- |
| Kim Cương | Mô hình CNN cải tiến (`improved.keras`) để đánh giá |
| Kim Cương | Bộ ảnh biến đổi cố định dùng để kiểm tra độ bền vững |
| Minh Hiếu | Kiến trúc và lịch sử huấn luyện CNN cải tiến |
| Minh Hiếu | Dữ liệu phục vụ trực quan hóa |
| Cả nhóm | Giao diện demo Streamlit hoàn chỉnh |
| Kim Cương | Báo cáo đã tổng hợp để hoàn thiện hình thức |
