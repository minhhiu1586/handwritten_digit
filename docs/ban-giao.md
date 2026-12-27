# Mốc phối hợp trong 4 tuần

| Hạn | Bàn giao | Nội dung | Cách kiểm tra |
| --- | --- | --- | --- |
| T1 N2 | Hiếu gửi Cương, Hiền | Chỉ số chia tập và ảnh mẫu | Đọc được 10 ảnh khác nhãn, trùng khớp mã ảnh trên ba máy. |
| T1 N4 | Cương gửi Hiếu, Hiền | `preprocess_mnist` | Chuyển `uint8 (N,28,28)` sang `float32 (N,28,28,1)` trong `[0,1]`. |
| T1 N7 | Hiếu gửi Cương, Hiền | `baseline.keras` và cấu hình | Từng hàng có 10 xác suất, tổng xấp xỉ 1. Hai bạn tái hiện đúng nhãn mẫu. |
| T2 N2 | Cương gửi Hiền | `preprocess_external_image` và `augment_image` | Ảnh nền sáng có nét sáng trên nền tối sau xử lý. Ảnh trống bị từ chối. Chỉ tăng cường ngẫu nhiên khi train. |
| T2 N2, N3 | Cương gửi Hiếu, Hiếu gửi Hiền | Dự đoán validation và ảnh sai | Tra được ảnh gốc theo `sample_id`. Chọn một lỗi cần kiểm chứng. |
| T2 N7 | Cả nhóm gửi Hiếu | Ảnh ngoài có nhãn | Chia trước `dev` và `eval`, mỗi lần viết chỉ dùng một ảnh. Chạy [kiểm tra ảnh ngoài](../data/README.md#kiểm-tra-trước-khi-bàn-giao), đối chiếu số mẫu từng người và từng nhãn. |
| T3 N2, N3 | Hiền gửi Cương, Hiếu | `improved.keras`, cấu hình và ảnh biến đổi | Chốt lựa chọn từ validation. Cố định mức nhiễu, góc xoay, độ mờ và danh sách mẫu cho cả hai mô hình. |
| T3 N6 | Cương gửi Hiếu, Hiền | `metrics.csv` và `predictions.csv` | Khớp số ảnh từng điều kiện. Từ đây Hiếu lập ma trận, Hiền so sánh. |
| T4 N1 đến N4 | Cả nhóm gửi Hiền, Hiền gửi Cương | Bản thảo, hình, nguồn và bảng đối chiếu | Hiền kiểm tra đủ nội dung, Cương kiểm tra hình thức, Hiếu xác nhận trích dẫn và số liệu. |
| T4 N7 | Cả nhóm | Demo và bản nộp | Chạy thử ảnh chuẩn, ảnh giấy, ảnh trống trên máy khác. Mỗi người giải thích một kết quả và một hạn chế. |
