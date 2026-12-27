# Nhật ký tiến độ của Nguyễn Minh Hiếu (SV2)

Cập nhật sau mỗi phiên làm việc hoặc sau khi merge Pull Request.

## Trạng thái hiện tại

- `M2.1` đã kiểm tra MNIST và thử quy trình nhập ảnh ngoài trên máy Hiếu. Chờ ảnh viết tay thực tế và hai bạn nghiệm thu.
- `M1.3` (Xây dựng và huấn luyện CNN cơ bản): Chưa bắt đầu
- `M2.3` (Phân tích lỗi và Confusion Matrix): Chưa bắt đầu
- `M3.3` (Trực quan hóa và chuẩn hóa hình ảnh): Chưa bắt đầu
- `M3.4` (Quản lý nguồn tài liệu và trích dẫn): Chưa bắt đầu

## Nhật ký theo ngày

| Ngày | Nhánh / Commit | Công việc đã hoàn thành | Tệp / Minh chứng | Ghi chú / Việc tiếp theo |
| --- | --- | --- | --- | --- |
| 2026-12-26 | `develop` | Khởi tạo bộ khung dự án theo cấu trúc module, Docker và nội quy Git | `README.md`, `src/`, `Dockerfile`, `CONTRIBUTING.md` | Triển khai `src/data/dataset.py` và bàn giao `data/splits/` vào T1 N2 |
| 2026-12-26 | `feature/hieu-dataset` | Cài đặt `src/data/dataset.py`, sinh bộ chia phân tầng cố định `54k/6k/10k` (`SEED=42`), xuất 10 ảnh mẫu `0..9` và chạy `pytest -v` trong Docker (5 passed, 0 failed) | `src/data/dataset.py`, `data/splits/split_summary.json`, `data/splits/samples/samples_manifest.csv`, `tests/test_dataset_baseline.py` | Mở PR vào `develop` để Kim Cương và Thanh Hiền kiểm tra khớp 10 ảnh mẫu; bước tiếp theo dựng CNN cơ bản `M1.3` |
| 2026-12-27 | `feature/hieu-dataset` | Bước 1.1 kiểm tra bộ chia trước khi đọc. Dừng khi sai cấu hình, chỉ số hoặc thông tin lưu kèm. Đã tạo lại từ MNIST trong thư mục tạm và khớp toàn bộ chỉ số. | `tests/test_dataset_baseline.py`, `data/README.md`. Docker có 26 ca đạt, 7 bỏ qua, 0 lỗi. | Giữ MNIST qua Keras. Bước 1.2 sẽ kiểm tra danh sách ảnh ngoài theo số mẫu thực tế. |
| 2026-12-27 | `feature/hieu-dataset` | Bước 1.1.1 chuyển sang Kaggle MNIST in CSV. Kiểm tra tải mới bằng Docker, đọc CSV và đọc lại bản lưu nhanh. Đối chiếu 70.000 nhãn và 54.880.000 điểm ảnh theo thứ tự gốc với bản Keras, không thấy sai khác. | `src/data/mnist_csv.py`, `tests/test_mnist_csv.py`, `data/README.md`. Docker có 37 ca đạt, 7 bỏ qua, 0 lỗi. | Cương và Hiền cần đồng bộ cấu hình, xác nhận 10 ảnh mẫu trước khi ghép nhánh. Bước 1.2 kiểm tra danh sách ảnh ngoài. |
| 2026-12-27 | `feature/hieu-dataset` | Bước 1.2 kiểm tra danh sách ảnh ngoài, phát hiện ảnh trùng giữa dev và eval, thống kê theo người và nhãn. Kiểm tra lại bộ chia và 10 ảnh mẫu sau khi bỏ bản Keras. | `src/data/external.py`, `tests/test_external.py`, `data/README.md`. Docker có 68 ca đạt, 7 bỏ qua, 0 lỗi. | Danh sách thật chưa có ảnh. Cương và Hiền cần đồng bộ cấu hình. Bước 1.3 đối chiếu màu ảnh từ tệp, camera và canvas. |
| 2026-12-27 | `feature/hieu-dataset` | Bước 1.3 thống nhất ảnh xám và RGB trước tiền xử lý. Đối chiếu màu, độ trong suốt, hướng EXIF và 10 ảnh MNIST qua tệp, luồng dữ liệu và mảng mô phỏng. | `src/data/image_input.py`, `tests/test_image_input.py`, `docs/quy-uoc-ky-thuat.md`. Docker có 85 ca đạt, 7 bỏ qua, 0 lỗi. | Chờ ghép với tiền xử lý của Cương và demo của Hiền để so nhãn. Bước 1.4 rà soát mã và các thay đổi còn lại. |
| 2026-12-27 | `feature/hieu-dataset` | Bước 1.4a rà soát 23 tệp có thay đổi, dọn chú thích, cập nhật kiểu ảnh và mô hình. Các ca chờ tiền xử lý và độ bền đã có điều kiện kiểm tra chặt hơn. | `CONTRIBUTING.md`, `docs/quy-uoc-ky-thuat.md`, `tests/test_preprocessing.py`, `tests/test_improved_predict.py` | Tiếp tục tách phần quản lý chỉ số MNIST khỏi `dataset.py`. |
| 2026-12-27 | `feature/hieu-dataset` | Bước 1.4b tách bộ chia khỏi `dataset.py`, giữ cách gọi cũ và bổ sung kiểm tra CSV, kiểu dữ liệu, kích thước và nhãn trong tệp đệm. | `src/data/splits.py`, `tests/test_mnist_csv.py`, `tests/test_dataset_baseline.py`. Docker có 94 ca đạt, 7 bỏ qua, 0 lỗi. Toàn bộ 70.000 ảnh và nhãn trong tệp đệm khớp CSV. Chỉ số và thống kê chia lại khớp bản đã lưu. | Bước 1.5 kiểm tra tổng thể dữ liệu trước khi bàn giao cho Cương và Hiền. |
| 2026-12-27 | `feature/hieu-dataset` | Bước 1.5 nghiệm thu MNIST trên máy Hiếu và bản sao tạm trong Docker chưa có CSV, tệp đệm. Cả hai lần đều đạt 5/5 ca, khớp 70.000 mẫu và 10 ảnh bàn giao. Thử riêng trên bản sao có một điểm ảnh sai và một ảnh mẫu bị thay, phát hiện đủ hai lỗi. | `tests/test_dataset_baseline.py`, [bảng xác nhận](../../docs/ban-giao.md#xác-nhận-mnist). Docker có 95 ca đạt, 7 bỏ qua, 0 lỗi. | Chờ Cương và Hiền xác nhận trên hai máy. Thu ảnh ngoài vào T2 N7. Tiếp theo xây dựng CNN cơ bản theo Mục 1.3. |
