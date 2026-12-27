# Quy ước kỹ thuật dùng chung (Data & Model Contract)

Ba thành viên thống nhất các thông số và giao diện hàm dưới đây trước khi viết code để có thể làm song song mà không lệch dữ liệu lúc ghép.

## 1. Thông số kỹ thuật chuẩn

| Thuộc tính | Quy ước thống nhất | Định nghĩa tại |
| --- | --- | --- |
| Ngôn ngữ | Python 3.11 | `Dockerfile` |
| Framework học sâu | TensorFlow / Keras (CPU) | `requirements.txt` |
| Xử lý ảnh | OpenCV (`opencv-python-headless`) | `requirements.txt` |
| Giao diện demo | Streamlit + `streamlit-drawable-canvas` | `src/app/streamlit_app.py` |
| Nguồn chính | Kaggle MNIST in CSV, đọc bằng pandas và NumPy | `src/data/mnist_csv.py` |
| Dữ liệu bổ sung | Ảnh viết tay của ba thành viên | `data/external/manifest.csv` |
| Hướng mở rộng | Kaggle EMNIST Letters, 26 lớp riêng | `src/evaluation/robustness.py` |
| Kích thước ảnh | `28 x 28` | `src/config.py` (`IMAGE_SIZE = 28`) |
| Số kênh màu | `1` (ảnh xám) | `src/config.py` (`NUM_CHANNELS = 1`) |
| Shape đầu vào CNN | `(N, 28, 28, 1)` | `src/config.py` (`INPUT_SHAPE`) |
| Kiểu dữ liệu | `float32` | `src/config.py` (`PIXEL_DTYPE`) |
| Miền giá trị pixel | `[0.0, 1.0]` | Chuẩn hóa đúng 1 lần duy nhất |
| Màu nền và nét chữ | Nền đen (0), nét chữ trắng (1) | Theo chuẩn MNIST |
| Nhãn phân lớp | Số nguyên từ 0 đến 9 (10 lớp) | `src/config.py` (`NUM_CLASSES = 10`) |
| Chia tập MNIST | `54.000` train / `6.000` val / `10.000` test | `src/config.py` (`SEED = 42`) |
| Định dạng mô hình | `.keras` | `models/baseline/`, `models/improved/` |
| Định dạng kết quả | `.csv` | `results/templates/*.csv` |

## 2. Hợp đồng giao diện hàm giữa các module

Các giá trị trong `src/config.py` giữ nguyên. Cương và Hiền dùng chung `SEED`, `INPUT_SHAPE` và `NUM_CLASSES` khi triển khai và kiểm thử. Khung hàm đã ghi rõ kiểu mảng NumPy và mô hình Keras. Tên hàm, thứ tự đối số và giá trị mặc định giữ nguyên.

### `src/data/dataset.py` (Minh Hiếu, SV2)
- Cương và Hiền cần đồng bộ `src/config.py` cùng mã đọc CSV. Trên máy mới, chạy [bước chuẩn bị MNIST](../data/README.md) trước khi huấn luyện hoặc đánh giá. Cách gọi `load_dataset()` giữ nguyên.
- `load_raw_mnist(raw_dir=RAW_DATA_DIR)` đọc `mnist/mnist_train.csv` và `mnist/mnist_test.csv` bên trong `raw_dir`. Chỉ thư mục mặc định hỗ trợ tự tải và dùng bộ nhớ đệm. `MNIST_DOWNLOAD_URL`, `MNIST_CSV_SHA256` và `MNIST_CACHE_PATH` đặt tại `src/config.py`.
- `mnist_csv.py` kiểm tra SHA-256 của hai CSV trước khi đọc tệp đệm. Nếu mã nguồn dữ liệu không khớp, kích thước mảng sai, ảnh khác kiểu `uint8`, nhãn khác kiểu `int64` hoặc ngoài khoảng 0 đến 9, hàm tạo lại tệp đệm từ CSV đã xác minh. Nếu chính CSV sai mã SHA-256, hàm báo lỗi.
- `load_dataset(seed=42, raw_dir=RAW_DATA_DIR, splits_dir=SPLITS_DIR)` trả về từ điển với 3 khóa `"train"`, `"val"`, `"test"`.
- Mỗi giá trị là tuple `(images, labels, sample_ids)`:
  - `images`: `np.ndarray` kiểu `uint8`, shape `(N, 28, 28)`.
  - `labels`: `np.ndarray` kiểu số nguyên, giá trị từ 0 đến 9.
  - `sample_ids` gồm nguồn và chỉ số gốc có 5 chữ số. Ví dụ `mnist_train_00123` thuộc nguồn huấn luyện gốc, còn `mnist_test_00123` thuộc tập kiểm tra chính thức.
- `create_or_load_splits(labels, seed=SEED, val_size=VALIDATION_SIZE, splits_dir=SPLITS_DIR, force=False)` trả về hai mảng chỉ số train và validation. Xem [nguồn dữ liệu và cách kiểm tra](../data/README.md).
- Hàm chia tập nằm trong `src/data/splits.py`. Cương và Hiền cần đồng bộ tệp này cùng `dataset.py` và `mnist_csv.py`. Cách gọi `from src.data.dataset import create_or_load_splits` vẫn dùng được.
- `export_sample_images(dataset, output_dir=SPLITS_DIR / "samples", split_name="train")` trả về danh sách `SampleRecord`. Mỗi bản ghi giữ bốn trường `sample_id`, `label`, `split` và `filename` như trong `samples_manifest.csv`.
- Khi cả ba tệp chia tập đều chưa có, hàm tạo bộ chia mới. Nếu chỉ thiếu một phần, sai cấu hình, sai thống kê, sai mã SHA-256 hoặc chỉ số không bao phủ đúng một lần từng ảnh gốc, hàm báo `ValueError` và giữ nguyên tệp. Chỉ dùng `force=True` khi chủ động tạo lại bộ chia.
- `load_external_dataset(manifest_path=EXTERNAL_MANIFEST_PATH, base_dir=EXTERNAL_DATA_DIR, split_filter=None)` trả về danh sách ảnh, mảng nhãn `int64` và danh sách mã theo thứ tự CSV. Ảnh xám hoặc RGB `uint8` giữ kích thước gốc sau khi chỉnh hướng chụp. Vùng trong suốt được đặt trên nền trắng. Phần chia 255 vẫn do `preprocessing.py` thực hiện.
- Cương và Hiền cần đồng bộ `EXTERNAL_WRITERS` và `EXTERNAL_SPLITS` trong `src/config.py`. Dùng `split_filter="dev"` khi thử nghiệm, `"eval"` sau khi chốt phương án. Giá trị `None` đọc cả hai tập để kiểm kê. Không ấn định số ảnh. Danh sách chỉ có tiêu đề trả về ba kết quả rỗng.
- `src/data/external.py` kiểm tra toàn bộ danh sách dù có lọc. Mã ảnh và đường dẫn phải duy nhất, không phân biệt hoa thường. Tiền tố `mnist_` dành cho MNIST. Ảnh giống hệt về kích thước và điểm ảnh sau khi đọc bị từ chối kể cả khi đổi tên. Ảnh một màu bị từ chối sớm. Phát hiện ảnh giấy có nhiễu nhưng không có chữ thuộc phần tiền xử lý. Xem [quy trình thu thập và kiểm tra](../data/README.md#ảnh-viết-tay-của-nhóm).

### Định dạng ảnh ngoài trước tiền xử lý (Minh Hiếu, SV2)

Hai hàm trong `src/data/image_input.py` trả về mảng NumPy `uint8` có giá trị 0 đến 255. Ảnh xám có dạng `(H, W)`, ảnh màu có dạng RGB `(H, W, 3)`. Cả hai giữ kích thước gốc theo hướng hiển thị. MNIST vẫn đi qua nhánh riêng `preprocess_mnist`.

| Nguồn | Cách đọc trong tầng dữ liệu hoặc `predict.py` |
| --- | --- |
| Ảnh trong danh sách của nhóm | `load_external_dataset()` đã gọi `read_image(path)` cho mỗi tệp |
| Tệp PNG/JPEG, ảnh tải lên hoặc chụp bằng Streamlit | `read_image(source)` nhận `Path`, luồng tệp nhị phân hoặc `bytes`. Hàm áp dụng hướng EXIF của ảnh |
| Mảng màu từ OpenCV | `image_from_array(image, color_order="BGR")`. Nếu có alpha, chọn `"BGRA"` |
| Mảng từ canvas | `image_from_array(canvas_result.image_data, color_order="RGBA")` |
| Mảng RGB hoặc xám | Khai báo `color_order="RGB"` hoặc `"GRAY"`. Ảnh xám có thể có một kênh cuối |

Ví dụ, điểm đỏ là `[255, 0, 0]` trong RGB và `[0, 0, 255]` trong BGR. Hai mảng đều có ba kênh nên người gọi phải khai báo đúng thứ tự. Mảng đầu vào cần ở đúng hướng. Với ảnh có thông tin xoay, ưu tiên đưa tệp gốc cho `read_image`.

Ảnh có kênh alpha được ghép lên nền trắng trước khi kiểm tra ảnh trống. Khi dùng canvas, chọn nét tối trên nền trắng hoặc trong suốt. Ảnh một màu, ảnh rỗng hoặc mảng sai kiểu sẽ bị từ chối. Không chia 255 tại bước này.

- **Kim Cương** dùng `cv2.COLOR_RGB2GRAY` cho ảnh màu, giữ ảnh xám hai chiều và thực hiện chuẩn hóa một lần trong `preprocessing.py`.
- **Thanh Hiền** chuyển dữ liệu từ giao diện cho `predict.py`. Sau khi đọc ảnh theo bảng trên, gọi cùng `preprocess_external_image` với chương trình đánh giá. Giao diện chỉ nhận đầu vào và hiển thị kết quả.

Kiểm tra từ thư mục gốc bằng `docker compose run --rm app pytest -v tests/test_image_input.py`. Kiểm tra nhãn dự đoán giữa demo và chương trình đánh giá thực hiện sau khi ghép mô hình.

### `src/data/preprocessing.py` và `src/data/augmentation.py` (Kim Cương, SV1)
- Khi `return_steps=True`, `preprocess_external_image` trả về cặp `(ảnh đã xử lý, ảnh trung gian theo tên bước)`. Mỗi giá trị trong từ điển ảnh trung gian là một mảng NumPy.
- `preprocess_mnist(images)` nhận `uint8 (N, 28, 28)`, trả `float32 (N, 28, 28, 1)` trong `[0, 1]`. Chỉ hàm của Kim Cương thực hiện chia 255 để tránh chuẩn hóa hai lần.
- `preprocess_external_image(image, return_steps=False)` nhận ảnh xám hoặc RGB `uint8` chứa một chữ số, trả `float32 (1, 28, 28, 1)` nền tối, nét sáng, giá trị trong `[0, 1]`. Nếu ảnh trống hoặc không phát hiện được chữ số thì báo `ValueError` rõ ràng.
- `augment_image(image, seed=None)` tạo biến thể nhẹ (xoay, dịch, tỷ lệ), chỉ dùng khi huấn luyện, không áp dụng cho tập validation hoặc test.

### `src/models/` và `src/training/` (Minh Hiếu, SV2 và Thanh Hiền, SV3)
- Cả hai mô hình CNN nhận đầu vào `(N, 28, 28, 1)` và trả về phân phối xác suất `(N, 10)` theo thứ tự chữ số 0 đến 9.
- Các phiên bản cải tiến có kiểm soát:
  - V0: CNN cơ bản của Minh Hiếu (`models/baseline/baseline.keras`).
  - V1: V0 thêm Dropout.
  - V2: V1 thêm Batch Normalization.
  - V3: V2 thêm Data Augmentation của Kim Cương (`models/improved/improved.keras`).
- Chọn mô hình tốt nhất dựa trên tập validation; giữ nguyên tập test cho đánh giá cuối.
- Ghi đầy đủ cấu hình huấn luyện (`epoch`, `batch_size`, `optimizer`, `learning_rate`), phiên bản tiền xử lý và lịch sử học cho từng lần chạy.

### `src/evaluation/` (Kim Cương, Minh Hiếu, Thanh Hiền)
- `generate_perturbed_samples(images, seed=SEED)` nhận mảng ảnh NumPy và trả về từ điển các mảng theo điều kiện. Khi cùng dữ liệu và seed, từng mảng phải khớp cả kiểu và giá trị điểm ảnh.
- `src/evaluation/evaluate.py` (Kim Cương) xuất kết quả vào `results/runs/<run_id>/` đúng cột theo `results/templates/`:
  - `metrics.csv`: `run_id,split,condition,class_id,n_samples,accuracy,precision,recall,f1,ms_per_image` (Accuracy và F1 lưu trong đoạn `[0, 1]`; `class_id` ghi `macro` cho dòng tổng hợp hoặc 0 đến 9 cho từng lớp).
  - `predictions.csv`: `run_id,sample_id,split,condition,y_true,y_pred,confidence`.
  - `runs.csv`: ghi thông số cấu hình mỗi lần chạy (kèm tên optimizer trong cột `notes`).
- `src/evaluation/error_analysis.py` (Minh Hiếu) ghi kết quả vào `results/analysis/`.
- `src/evaluation/compare.py` (Thanh Hiền) ghi bảng so sánh vào `results/comparisons/`.
- `src/evaluation/robustness.py` (Thanh Hiền) dùng bộ ảnh biến đổi cố định chung cho cả hai mô hình và phân tích yêu cầu mở rộng sang EMNIST Letters (26 lớp).

## 3. Ví dụ import chuẩn giữa các thành viên

```python
from src.config import SEED, BASELINE_MODEL_PATH
from src.data.dataset import load_dataset
from src.data.preprocessing import preprocess_mnist
from src.models.baseline_model import build_baseline_model
```

Dữ liệu ảnh thô và mô hình `.keras` dung lượng lớn không đưa lên Git. Khi có tệp chính thức, ghi đường dẫn chia sẻ nội bộ vào `data/README.md` hoặc `members/<HoTenSV>/worklog.md`.
