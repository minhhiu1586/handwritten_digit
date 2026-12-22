# Quy ước kỹ thuật dùng chung (Data & Model Contract)

Tài liệu này chốt hợp đồng dữ liệu và giao diện hàm giữa 3 thành viên để có thể lập trình song song mà không bị lỗi khi tích hợp.

---

## 1. Thông số kỹ thuật chuẩn

| Thuộc tính | Quy ước thống nhất | Định nghĩa tại |
| --- | --- | --- |
| Ngôn ngữ | Python 3.11 | `Dockerfile` |
| Framework học sâu | TensorFlow / Keras (CPU) | `requirements.txt` |
| Xử lý ảnh | OpenCV (`opencv-python-headless`) | `requirements.txt` |
| Giao diện demo | Streamlit + `streamlit-drawable-canvas` | `src/app/streamlit_app.py` |
| Kích thước ảnh | `28 × 28` | `src/config.py` (`IMAGE_SIZE = 28`) |
| Số kênh màu | `1` (ảnh xám) | `src/config.py` (`NUM_CHANNELS = 1`) |
| Shape đầu vào CNN | `(N, 28, 28, 1)` | `src/config.py` (`INPUT_SHAPE`) |
| Kiểu dữ liệu | `float32` | `src/config.py` (`PIXEL_DTYPE`) |
| Miền giá trị pixel | `[0.0, 1.0]` | Chuẩn hóa đúng 1 lần duy nhất |
| Màu nền / Màu nét chữ | Nền **đen (0)**, nét chữ **trắng (1)** | Thống nhất theo chuẩn MNIST |
| Nhãn phân lớp | Số nguyên `0–9` (10 lớp) | `src/config.py` (`NUM_CLASSES = 10`) |
| Chia tập MNIST | `54.000` train / `6.000` val / `10.000` test | `src/config.py` (`SEED = 42`) |
| Định dạng mô hình | `.keras` | `models/baseline/`, `models/improved/` |
| Định dạng kết quả | `.csv` | `results/templates/*.csv` |

---

## 2. Hợp đồng giao diện hàm giữa các module

### `src/data/dataset.py` (Minh Hiếu — SV2)
- `load_dataset(seed=42)` trả về từ điển với 3 khóa `"train"`, `"val"`, `"test"`.
- Mỗi giá trị là tuple `(images, labels, sample_ids)`:
  - `images`: `np.ndarray` kiểu `uint8`, shape `(N, 28, 28)`.
  - `labels`: `np.ndarray` kiểu số nguyên, giá trị `0–9`.
  - `sample_ids`: danh sách chuỗi mã ảnh duy nhất chứa nguồn và chỉ số gốc (ví dụ `mnist_train_000123`).
- Chỉ số chia tập được lưu cố định vào `data/splits/` để cả nhóm tái lập chính xác.

### `src/data/preprocessing.py` & `src/data/augmentation.py` (Kim Cương — SV1)
- `preprocess_mnist(images)`: nhận `uint8 (N, 28, 28)`, trả `float32 (N, 28, 28, 1)` trong `[0, 1]`. **Chỉ hàm của Kim Cương thực hiện chia 255** để tránh chia 2 lần.
- `preprocess_external_image(image, return_steps=False)`: nhận ảnh xám hoặc RGB `uint8` chứa một chữ số; trả `float32 (1, 28, 28, 1)` nền tối, nét sáng, giá trị trong `[0, 1]`. Nếu ảnh trống / không phát hiện được chữ số phải báo `ValueError` rõ ràng.
- `augment_image(image, seed=None)`: tạo biến thể nhẹ (xoay, dịch, tỷ lệ) **chỉ sử dụng khi huấn luyện**; không áp dụng cho tập validation/test.

### `src/models/` & `src/training/` (Minh Hiếu — SV2 & Thanh Hiền — SV3)
- Cả hai mô hình CNN đều nhận đầu vào `(N, 28, 28, 1)` và trả về phân phối xác suất `(N, 10)` theo đúng thứ tự chữ số `0` đến `9`.
- Quy ước phiên bản cải tiến có kiểm soát:
  - **V0:** CNN cơ bản của Minh Hiếu (`models/baseline/baseline.keras`).
  - **V1:** V0 + Dropout.
  - **V2:** V1 + Batch Normalization.
  - **V3:** V2 + Data Augmentation của Kim Cương (`models/improved/improved.keras`).
- Lựa chọn mô hình tốt nhất dựa trên tập **validation**; giữ nguyên tập **test** chỉ cho đánh giá cuối cùng.
- Lưu kèm cấu hình, phiên bản tiền xử lý và lịch sử huấn luyện cho mỗi lần chạy.

### `src/evaluation/` (Kim Cương, Minh Hiếu, Thanh Hiền)
- `src/evaluation/evaluate.py` (Kim Cương) xuất kết quả vào `results/runs/<run_id>/` đúng cột theo `results/templates/`:
  - `metrics.csv`: `run_id,split,condition,class_id,n_samples,accuracy,precision,recall,f1,ms_per_image` (Accuracy/F1 lưu dạng `0–1`; `class_id` ghi `macro` cho dòng tổng hợp hoặc `0–9` cho từng lớp).
  - `predictions.csv`: `run_id,sample_id,split,condition,y_true,y_pred,confidence`.
  - `runs.csv`: ghi thông số cấu hình mỗi lần chạy.
- `src/evaluation/error_analysis.py` (Minh Hiếu) ghi kết quả vào `results/analysis/`.
- `src/evaluation/compare.py` (Thanh Hiền) ghi kết quả so sánh vào `results/comparisons/`.
- `src/evaluation/robustness.py` (Thanh Hiền) dùng bộ ảnh biến đổi cố định tách riêng (chung cho cả hai mô hình) và phân tích yêu cầu mở rộng sang EMNIST Letters (26 lớp).

---

## 3. Ví dụ import chuẩn giữa các thành viên

```python
from src.config import SEED, BASELINE_MODEL_PATH
from src.data.dataset import load_dataset
from src.data.preprocessing import preprocess_mnist
from src.models.baseline_model import build_baseline_model
```

> Dữ liệu ảnh thô và mô hình `.keras` có dung lượng lớn không commit lên Git. Khi có tệp chính thức, ghi đường dẫn chia sẻ nội bộ vào `data/README.md` hoặc `members/<HoTenSV>/worklog.md`.
