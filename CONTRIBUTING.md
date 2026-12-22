# Nội quy dự án và Quy trình cộng tác (CONTRIBUTING)

Tài liệu này quy định cách tổ chức nhánh Git, chuẩn viết commit tiếng Việt có dấu, cách chạy chương trình, kiểm thử và quyền phụ trách thư mục cho nhóm 3 thành viên.

---

## 1. Quy ước nhánh Git (Git Flow)

Dự án sử dụng mô hình nhánh:

```text
main
└── develop
    ├── feature/cuong-<chuc-nang>    # Ví dụ: feature/cuong-preprocessing, feature/cuong-evaluate
    ├── feature/hieu-<chuc-nang>     # Ví dụ: feature/hieu-dataset, feature/hieu-baseline-cnn
    └── feature/hien-<chuc-nang>     # Ví dụ: feature/hien-improved-cnn, feature/hien-streamlit-app
```

### Quy tắc bắt buộc

1. **Nhánh `main`:** Chỉ chứa các phiên bản ổn định đã kiểm thử đầy đủ (chốt mốc tuần hoặc bản nộp cuối). **Không push trực tiếp lên `main`.**
2. **Nhánh `develop`:** Nhánh tích hợp chung của cả nhóm. Mọi tính năng mới đều tách từ `develop` và merge ngược lại vào `develop` qua **Pull Request (PR)**.
3. **Nhánh tính năng `feature/<ten>-<chuc-nang>`:**
   - `<ten>` viết thường không dấu: `cuong`, `hieu`, `hien`.
   - `<chuc-nang>` viết thường, ngắn gọn, nối nhau bằng dấu `-` (ví dụ: `feature/cuong-augmentation`, `feature/hieu-error-analysis`, `feature/hien-robustness`).
   - Nên tạo nhánh nhỏ theo từng đầu việc, làm xong kiểm thử rồi merge sớm để tránh xung đột code (merge conflict).
4. **Đồng bộ trước khi làm việc:** Luôn cập nhật nhánh `develop` mới nhất trước khi tách nhánh mới hoặc mở PR:
   ```bash
   git checkout develop
   git pull origin develop
   git checkout -b feature/<ten>-<chuc-nang>
   ```

---

## 2. Quy chuẩn Commit (Tiếng Việt có dấu)

Nhóm áp dụng chuẩn **Conventional Commits** kết hợp mô tả **tiếng Việt có dấu rõ ràng**, commit thường xuyên theo từng bước nhỏ hoàn chỉnh (không dồn nhiều ngày vào 1 commit lớn).

### Cú pháp

```text
<loại>(<phạm-vi>): <mô tả ngắn gọn bằng tiếng Việt có dấu>
```

### Các `<loại>` được dùng

| Loại | Ý nghĩa | Ví dụ chuẩn |
| --- | --- | --- |
| `feat` | Thêm tính năng hoặc thuật toán mới | `feat(preprocessing): cài đặt hàm tiền xử lý ảnh viết tay thực tế` |
| `fix` | Sửa lỗi chương trình hoặc sai lệch dữ liệu | `fix(dataset): sửa lỗi trùng mã sample_id giữa tập train và val` |
| `docs` | Cập nhật báo cáo, tài liệu, README, worklog | `docs(cuong): cập nhật nhật ký tiến độ tuần 1 và khảo sát histogram` |
| `refactor` | Tối ưu hoặc tái cấu trúc code (không đổi chức năng) | `refactor(models): tách hàm khởi tạo khối Conv-BN dùng chung` |
| `test` | Thêm hoặc cập nhật kiểm thử tự động trong `tests/` | `test(preprocessing): bổ sung kiểm thử từ chối ảnh trắng` |
| `chore` | Cấu hình Docker, `requirements.txt`, `.gitignore` | `chore(docker): bổ sung streamlit-drawable-canvas vào requirements` |

### Lưu ý khi commit

- Tiêu đề commit ngắn gọn (khuyến nghị ≤ 72 ký tự), **bắt buộc dùng tiếng Việt có dấu** ở phần mô tả.
- Không commit dữ liệu thô (`data/raw/`), tệp mô hình nặng (`*.keras`, `*.h5`), thư mục `.venv/` hay `__pycache__/`.
- Sau mỗi đầu việc hoàn thành hoặc cuối buổi làm việc, cập nhật `members/<HoTenSV>/worklog.md`.

---

## 3. Quy trình Pull Request (PR) & Kiểm duyệt

1. Trước khi mở PR vào `develop`, chạy kiểm thử từ thư mục gốc:
   ```bash
   pytest -v
   ```
   (hoặc `docker compose run --rm app pytest -v`).
2. Mô tả PR cần ghi rõ:
   - Mã mục công việc tương ứng (ví dụ: `Mục 1.2`, `Mục 2.1`).
   - Các tệp đã thay đổi và cách kiểm tra.
   - Đã cập nhật `worklog.md` hay chưa.
3. **Review tối thiểu 1 thành viên khác** trước khi merge vào `develop`.
4. **Thay đổi tệp dùng chung (`src/config.py`, `docs/quy-uoc-ky-thuat.md`, `requirements.txt`, `Dockerfile`):** Cần cả 2 thành viên còn lại xác nhận trước khi merge.
5. Chỉ đánh dấu `"Hoàn thành"` trong `docs/tien-do.csv` khi **người nhận bàn giao** đã kiểm tra đạt tiêu chí nghiệm thu và có đường dẫn minh chứng.

---

## 4. Quy tắc chạy mã nguồn & Import Python

- **Luôn chạy lệnh từ thư mục gốc dự án** (`handwritten_digit/`).
- **Luôn import tuyệt đối từ gói `src`**, ví dụ:
  ```python
  from src.config import INPUT_SHAPE, SEED
  from src.data.dataset import load_dataset
  from src.data.preprocessing import preprocess_mnist, preprocess_external_image
  from src.data.augmentation import augment_image
  from src.models.baseline_model import build_baseline_model
  ```
- **Chạy script bằng cờ `-m`** để tránh lỗi `ModuleNotFoundError`:
  ```bash
  python -m src.training.train_baseline
  python -m src.training.train_improved
  ```
- **Chạy giao diện Streamlit:**
  ```bash
  streamlit run src/app/streamlit_app.py
  # Hoặc qua Docker:
  docker compose up --build
  ```

---

## 5. Quyền phụ trách chính theo thư mục và module

| Đường dẫn | Người phụ trách chính | Ghi chú phối hợp |
| --- | --- | --- |
| `src/config.py` | Cả nhóm thống nhất | Thay đổi phải thông báo cả nhóm trước |
| `src/data/preprocessing.py`, `src/data/augmentation.py`, `src/evaluation/evaluate.py` | Kim Cương (SV1) | Bàn giao interface sớm cho Hiếu & Hiền |
| `src/data/dataset.py`, `src/models/baseline_model.py`, `src/training/train_baseline.py`, `src/evaluation/error_analysis.py`, `src/evaluation/visualize.py` | Minh Hiếu (SV2) | Triển khai `dataset.py` đầu tiên (T1 · N2) |
| `src/models/improved_model.py`, `src/training/train_improved.py`, `src/evaluation/compare.py`, `src/evaluation/robustness.py`, `src/app/` | Thanh Hiền (SV3) | Sử dụng chung `data/splits/` và `preprocessing.py` |
| `tests/test_preprocessing.py` | Kim Cương (SV1) | Chạy bằng `pytest -v` |
| `tests/test_dataset_baseline.py` | Minh Hiếu (SV2) | Chạy bằng `pytest -v` |
| `tests/test_improved_predict.py` | Thanh Hiền (SV3) | Chạy bằng `pytest -v` |
| `members/TranDangThiKimCuong/` | Kim Cương (SV1) | Tài liệu nghiên cứu & `worklog.md` |
| `members/NguyenMinhHieu/` | Minh Hiếu (SV2) | Tài liệu nghiên cứu & `worklog.md` |
| `members/LeNguyenThanhHien/` | Thanh Hiền (SV3) | Tài liệu nghiên cứu & `worklog.md` |
| `data/`, `models/baseline/`, `results/analysis/`, `reports/figures/` | Minh Hiếu (SV2) | Quản lý chia tập & biểu đồ chuẩn hóa |
| `results/runs/` | Kim Cương (SV1) | Xuất theo mẫu `results/templates/*.csv` |
| `models/improved/`, `results/comparisons/` | Thanh Hiền (SV3) | So sánh trực tiếp với baseline |
| `reports/` | Thanh Hiền tổng hợp, Kim Cương rà soát hình thức | Đối chiếu đủ 15 tiêu chí trong `reports/doi-chieu.md` |
