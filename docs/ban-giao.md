# Mốc phối hợp trong 4 tuần

| Hạn | Bàn giao | Nội dung | Cách kiểm tra |
| --- | --- | --- | --- |
| T1 N2 | Hiếu gửi Cương, Hiền | Chỉ số chia tập và ảnh mẫu | [Xác nhận MNIST](#xác-nhận-mnist) trên ba máy, khớp cả 10 mã ảnh. |
| T1 N4 | Cương gửi Hiếu, Hiền | `preprocess_mnist` | Chuyển `uint8 (N,28,28)` sang `float32 (N,28,28,1)` trong `[0,1]`. |
| T1 N7 | Hiếu gửi Cương, Hiền | `baseline.keras` và cấu hình | Từng hàng có 10 xác suất, tổng xấp xỉ 1. Hai bạn tái hiện đúng nhãn mẫu. |
| T2 N2 | Cương gửi Hiền | `preprocess_external_image` và `augment_image` | Ảnh nền sáng có nét sáng trên nền tối sau xử lý. Ảnh trống bị từ chối. Chỉ tăng cường ngẫu nhiên khi train. |
| T2 N2, N3 | Cương gửi Hiếu, Hiếu gửi Hiền | Dự đoán validation và ảnh sai | Tra được ảnh gốc theo `sample_id`. Chọn một lỗi cần kiểm chứng. |
| T2 N7 | Cả nhóm gửi Hiếu | Ảnh ngoài có nhãn | Chia trước `dev` và `eval`, mỗi lần viết chỉ dùng một ảnh. Chạy [kiểm tra ảnh ngoài](../data/README.md#kiểm-tra-trước-khi-bàn-giao), đối chiếu số mẫu từng người và từng nhãn. |
| T3 N2, N3 | Hiền gửi Cương, Hiếu | `improved.keras`, cấu hình và ảnh biến đổi | Chốt lựa chọn từ validation. Cố định mức nhiễu, góc xoay, độ mờ và danh sách mẫu cho cả hai mô hình. |
| T3 N6 | Cương gửi Hiếu, Hiền | `metrics.csv` và `predictions.csv` | Khớp số ảnh từng điều kiện. Từ đây Hiếu lập ma trận, Hiền so sánh. |
| T4 N1 đến N4 | Cả nhóm gửi Hiền, Hiền gửi Cương | Bản thảo, hình, nguồn và bảng đối chiếu | Hiền kiểm tra đủ nội dung, Cương kiểm tra hình thức, Hiếu xác nhận trích dẫn và số liệu. |
| T4 N7 | Cả nhóm | Demo và bản nộp | Chạy thử ảnh chuẩn, ảnh giấy, ảnh trống trên máy khác. Mỗi người giải thích một kết quả và một hạn chế. |

## Xác nhận MNIST

Mỗi người dùng cùng phiên bản dự án, chạy từ thư mục gốc và ghi lại mã commit cùng kết quả TC-01. Nếu máy chưa có CSV, xem [cách tải MNIST](../data/README.md#chuẩn-bị-mnist-trên-máy-mới).

```powershell
git rev-parse --short HEAD
docker compose run --rm --build app python -m pytest -q -s tests/test_dataset_baseline.py -k mnist
```

Kết quả cần có `5 passed`, 54.000 ảnh train, 6.000 ảnh val và 10.000 ảnh test. Mã SHA-256 của hai dãy chỉ số là `b8df6285fc405f21226b32f2c759d9041f134481c128eae558e9348bf167d669`. Đối chiếu từng mã theo nhãn trong bảng dưới đây.

| Nhãn | Ảnh | Mã mẫu | Nhãn | Ảnh | Mã mẫu |
| --- | --- | --- | --- | --- | --- |
| 0 | ![Số 0](../data/splits/samples/digit_0_mnist_train_00001.png) | `mnist_train_00001` | 5 | ![Số 5](../data/splits/samples/digit_5_mnist_train_00000.png) | `mnist_train_00000` |
| 1 | ![Số 1](../data/splits/samples/digit_1_mnist_train_00003.png) | `mnist_train_00003` | 6 | ![Số 6](../data/splits/samples/digit_6_mnist_train_00013.png) | `mnist_train_00013` |
| 2 | ![Số 2](../data/splits/samples/digit_2_mnist_train_00005.png) | `mnist_train_00005` | 7 | ![Số 7](../data/splits/samples/digit_7_mnist_train_00015.png) | `mnist_train_00015` |
| 3 | ![Số 3](../data/splits/samples/digit_3_mnist_train_00007.png) | `mnist_train_00007` | 8 | ![Số 8](../data/splits/samples/digit_8_mnist_train_00017.png) | `mnist_train_00017` |
| 4 | ![Số 4](../data/splits/samples/digit_4_mnist_train_00002.png) | `mnist_train_00002` | 9 | ![Số 9](../data/splits/samples/digit_9_mnist_train_00004.png) | `mnist_train_00004` |

| Máy | Ngày kiểm tra | Kết quả TC-01 |
| --- | --- | --- |
| Nguyễn Minh Hiếu | 27/12/2026 | Đạt 5/5 ca, khớp 10/10 ảnh. Bản sao tạm tải mới từ Kaggle trong cùng Docker cũng đạt. |
| Trần Đặng Thị Kim Cương | | Chờ xác nhận |
| Lê Nguyễn Thanh Hiền | | Chờ xác nhận |

Nếu kết quả lệch, ghi mã commit, tên ca lỗi và dòng báo lỗi đầu tiên. Giữ nguyên thư mục `data/splits/` để nhóm cùng đối chiếu. Ảnh viết tay của nhóm được kiểm kê riêng tại mốc T2 N7.
