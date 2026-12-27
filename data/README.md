# Dữ liệu · Minh Hiếu quản lý

## Nguồn dữ liệu của đề tài 21

- Nhóm dùng [MNIST in CSV của oddrationale trên Kaggle](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv) làm nguồn chính. Mỗi dòng gồm nhãn từ 0 đến 9 và 784 điểm ảnh, theo thứ tự từ `1x1` đến `28x28`.
- [EMNIST trên Kaggle](https://www.kaggle.com/datasets/crawford/emnist) có nhiều tập con. Nhóm chọn Letters để phân tích hướng mở rộng sang 26 chữ cái tiếng Anh. Tập này tách riêng khỏi thí nghiệm chữ số.

## Chuẩn bị MNIST trên máy mới

Chạy từ thư mục gốc với Docker Desktop. Lần đầu cần mạng nếu chưa có hai tệp CSV.

```powershell
docker compose run --rm app python -m src.data.dataset
```

1. Nếu cả hai CSV chưa có, chương trình tải gói công khai từ Kaggle. Nếu tải tự động thất bại, mở liên kết MNIST ở trên, chọn Download và giải nén `mnist_train.csv` cùng `mnist_test.csv` trực tiếp vào `data/raw/mnist/`.
2. Chương trình kiểm tra SHA-256 của từng CSV theo `src/config.py`. Nếu thiếu một tệp hoặc sai phiên bản, hãy đối chiếu lại với nhóm. Giữ nguyên thứ tự dòng và nội dung gốc của CSV.
3. pandas đọc theo lô. NumPy chuyển mỗi hàng thành ảnh xám `uint8` kích thước 28 × 28. Chỉ `preprocessing.py` chuẩn hóa điểm ảnh về [0, 1].
4. Các lần chạy sau kiểm tra lại hai CSV và dùng bản lưu nhanh `data/processed/mnist.npz`. Không đưa CSV, tệp nén và bản lưu nhanh lên Git.

Ngày 27/12/2026, nhóm đối chiếu từng ảnh theo thứ tự gốc với bản MNIST đã tải qua Keras trên máy Hiếu. Cả 60.000 ảnh huấn luyện và 10.000 ảnh kiểm tra đều khớp nhãn và từng điểm ảnh. Nhóm giữ nguyên bộ chia và 10 ảnh mẫu. Tệp cũ `data/raw/mnist.npz` không còn được đọc. TensorFlow/Keras dùng để xây dựng và huấn luyện CNN.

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
