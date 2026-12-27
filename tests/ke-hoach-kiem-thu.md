# Kế hoạch kiểm thử hệ thống (Nhận dạng chữ số viết tay)

## 1. Phạm vi và cấp độ kiểm thử

| Cấp độ | Công cụ / Hình thức | Mục tiêu |
| --- | --- | --- |
| Unit Test | `pytest` (`tests/test_*.py`) | Kiểm tra hợp đồng dữ liệu (shape, dtype, `[0, 1]`), không chia 255 hai lần, chia tập không trùng `sample_id`, đầu ra `(N, 10)` và tính tái lập theo `SEED=42`. |
| Integration Test | Chạy pipeline đầy đủ trên 10 ảnh mẫu | Đảm bảo `dataset`, `preprocessing`, mô hình, `evaluate` và `predict_digit` trên giao diện demo trả về cùng nhãn trên cùng ảnh và cùng mô hình. |
| System và Demo Test | Streamlit UI và Docker (`docker compose up`) | Kiểm tra giao diện trên máy khác, xử lý ảnh giấy chụp thực tế, chụp camera, ảnh vẽ trực tiếp, ảnh trắng và thời gian phản hồi. |

## 2. Danh sách ca kiểm thử trọng yếu

| Mã TC | Nhóm | Mô tả kịch bản | Kết quả mong đợi | Phụ trách | Trạng thái |
| :---: | --- | --- | --- | :---: | :---: |
| `TC-01` | Dữ liệu | [Nghiệm thu MNIST](../docs/ban-giao.md#xác-nhận-mnist) với `load_dataset(seed=42)` trên 3 máy | Đúng `54.000 / 6.000 / 10.000` mẫu, không trùng `sample_id` giữa các tập, khớp CSV gốc và 10 ảnh mẫu | SV2 | Đạt trên máy SV2, chờ SV1 và SV3 |
| `TC-02` | Tiền xử lý | Chạy `preprocess_mnist()` trên ảnh `uint8 (N, 28, 28)` | Trả `float32 (N, 28, 28, 1)` thuộc `[0.0, 1.0]`, không bị chia 255 hai lần | SV1 | Chưa chạy |
| `TC-03` | Tiền xử lý | Đưa ảnh viết tay nền trắng nét tối chụp từ giấy vào `preprocess_external_image()` | Đảo màu thành nền tối nét sáng, cắt sát chữ, giữ tỷ lệ, căn giữa `28 x 28`, hiển thị đủ ảnh trung gian | SV1 | Chưa chạy |
| `TC-04` | Tiền xử lý | Đưa ảnh trắng hoàn toàn hoặc không có chữ số vào `preprocess_external_image()` | Phát sinh `ValueError` với thông báo rõ ràng, không dự đoán bừa | SV1 | Chưa chạy |
| `TC-05` | Tăng cường | Gọi `augment_image(img, seed=42)` | Giữ nguyên shape `(28, 28, 1)` và miền `[0, 1]`, chỉ chạy ở tập train | SV1 | Chưa chạy |
| `TC-06` | Mô hình | Lưu và tải lại `baseline.keras` và `improved.keras` | Đầu ra shape `(N, 10)`, tổng xác suất mỗi hàng xấp xỉ `1.0`, dự đoán trên 10 ảnh mẫu giống hệt trước khi lưu | SV2 / SV3 | Chưa chạy |
| `TC-07` | Đánh giá | Chạy `evaluate_model()` trên tập test và ảnh biến đổi | Xuất đúng cột theo `results/templates/*.csv`; số dòng `predictions.csv` khớp số mẫu; accuracy tự tính lại khớp `metrics.csv` | SV1 | Chưa chạy |
| `TC-08` | Phân tích lỗi | Chạy `analyze_errors()` từ `predictions.csv` | Ma trận nhầm lẫn `10 x 10` có tổng các ô bằng đúng số mẫu; truy ngược được ảnh gốc theo `sample_id` | SV2 | Chưa chạy |
| `TC-09` | Độ bền vững | Gọi `generate_perturbed_samples(images, seed=42)` | Tạo bộ ảnh xoay, nhiễu, mờ, lệch vị trí cố định dùng chung cho cả 2 mô hình | SV3 | Chưa chạy |
| `TC-10` | Demo UI | Nạp ảnh chuẩn, ảnh giấy, chụp camera (`st.camera_input`), vẽ trực tiếp và ảnh trống trên Streamlit (qua Docker) | Hiển thị ảnh gốc, ảnh trung gian, nhãn dự đoán, biểu đồ xác suất 10 lớp; cùng nhãn với `evaluate.py`; ảnh trống hiện cảnh báo rõ | SV3 | Chưa chạy |
| `TC-11` | Ảnh ngoài | Chạy `python -m src.data.external` và kiểm tra riêng `dev`, `eval` | Đủ tệp, đúng nhãn từng ảnh, không trùng mã, đường dẫn hay điểm ảnh. Đối chiếu số lượng theo người và nhãn. | SV2 | Đạt với ảnh thử. Chờ ảnh thật. |
| `TC-12` | Định dạng ảnh | Đọc cùng mẫu từ tệp, luồng ảnh, mảng OpenCV và RGBA mô phỏng canvas | Khớp điểm ảnh, màu, hướng và kiểu `uint8`. Ảnh hoàn toàn trong suốt bị từ chối. | SV2 | Kiểm tra ở tầng dữ liệu. Demo thật thuộc TC-10. |

## 3. Điều kiện nghiệm thu trước khi nộp

1. `pytest -v` (hoặc `docker compose run --rm app pytest -v`) đạt `0 failed`.
2. Ảnh minh chứng demo được lưu tại `results/demo/` và chạy thành công trên ít nhất 1 máy khác trong tuần 4.
3. Đủ 15 tiêu chí được đối chiếu kèm đường dẫn minh chứng trong [docs/doi-chieu-yeu-cau.md](../docs/doi-chieu-yeu-cau.md).
