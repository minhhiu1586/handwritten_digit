# Dữ liệu · Minh Hiếu quản lý

## Nguồn dữ liệu của đề tài 21

- [MNIST in CSV trên Kaggle](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv) chứa chữ số viết tay từ 0 đến 9. Mỗi dòng biểu diễn nhãn và 784 giá trị điểm ảnh của một ảnh 28 × 28.
- [EMNIST trên Kaggle](https://www.kaggle.com/datasets/crawford/emnist) có nhiều tập con. Nhóm chọn Letters để phân tích hướng mở rộng sang 26 chữ cái tiếng Anh. Tập này tách riêng khỏi thí nghiệm chữ số.

Mã hiện tại tải MNIST qua [Keras](https://keras.io/api/datasets/mnist/) và lưu ở `data/raw/mnist.npz`. Khi báo cáo thí nghiệm, hãy ghi đúng nguồn đã dùng. Nếu chuyển sang CSV, cần đối chiếu nhãn và điểm ảnh theo đúng thứ tự của từng tập trước khi dùng lại chỉ số.

## Bộ chia MNIST

MNIST có sẵn 60.000 ảnh huấn luyện và 10.000 ảnh kiểm tra. Nhóm giữ riêng 10.000 ảnh kiểm tra để đánh giá cuối. Trong 60.000 ảnh còn lại, nhóm chia theo nhãn với `SEED = 42` để tỉ lệ từng chữ số gần như nhau ở hai tập.

| Tệp trong `data/splits/` | Nội dung | Mục đích |
| --- | --- | --- |
| `train_indices.npy` | 54.000 vị trí ảnh gốc | Dùng để học trọng số |
| `val_indices.npy` | 6.000 vị trí ảnh gốc | Dùng để chọn cấu hình và phân tích lỗi |
| `split_summary.json` | Seed, kích thước, số ảnh theo lớp và SHA-256 của hai dãy chỉ số | Đối chiếu khi đọc lại |

Ví dụ, `mnist_train_00017` trỏ đến ảnh thứ 18 của tập gốc vì chỉ số bắt đầu từ 0. Cả train và validation đều giữ tiền tố `mnist_train_`. Muốn biết ảnh thuộc tập nào, hãy tra hai danh sách chỉ số.

Từ thư mục gốc, chạy lệnh sau để tạo lại bộ chia trong thư mục tạm và đối chiếu với hai tệp của nhóm.

```powershell
docker compose run --rm app pytest -v tests/test_dataset_baseline.py -k split
```

Nếu có lỗi, giữ lại tệp hiện tại để kiểm tra và đối chiếu với bản nhóm đã thống nhất. Khi cần tạo lại, dùng thư mục riêng và so sánh kết quả trước khi thay thế bản chung.

## Ảnh viết tay của nhóm

Lưu mã mẫu cố định trong splits/. Đặt ảnh thật trong external/<tên thư mục người viết>/7_001.png cho chữ số 7 mẫu 001. Mã ảnh gồm tên người viết và tên mẫu để tránh trùng. Đăng ký trong external/manifest.csv. Nếu thu 10 ảnh mỗi số mỗi người, có thể dành trước 3 ảnh mỗi số mỗi người để phát triển và 7 để đánh giá (90 và 210 ảnh). Đây là kiểm tra trên ba người đã biết. Không suy rộng thành kết quả cho người viết mới.
