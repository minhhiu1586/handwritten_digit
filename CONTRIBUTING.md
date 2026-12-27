# Quy ước đóng góp và làm việc nhóm

## 1. Quy trình nhánh Git

```text
main
└── develop
    ├── feature/cuong-<chuc-nang>    # Ví dụ: feature/cuong-preprocessing, feature/cuong-evaluate
    ├── feature/hieu-<chuc-nang>     # Ví dụ: feature/hieu-dataset, feature/hieu-baseline-cnn
    ├── feature/hien-<chuc-nang>     # Ví dụ: feature/hien-improved-cnn, feature/hien-streamlit-app
    ├── fix/<mo-ta>                  # Sửa lỗi, ví dụ: fix/loi-chuan-hoa-hai-lan
    ├── docs/<mo-ta>                 # Cập nhật báo cáo, sơ đồ, tài liệu
    └── data/<mo-ta>                 # Cập nhật chia tập dữ liệu hoặc manifest ảnh ngoài
```

1. Nhánh `main` chỉ giữ các bản ổn định đã kiểm thử đầy đủ (chốt mốc tuần hoặc bản nộp cuối). Không push trực tiếp lên `main` sau commit khởi tạo ban đầu.
2. Nhánh `develop` là nhánh tích hợp chung hằng ngày. Mọi thay đổi đều tách từ `develop` và merge lại qua Pull Request (PR).
3. Với nhánh `feature/<ten>-<chuc-nang>`, phần `<ten>` viết thường không dấu (`cuong`, `hieu`, `hien`), phần `<chuc-nang>` ngắn gọn nối bằng dấu `-` (ví dụ `feature/cuong-augmentation`, `feature/hieu-error-analysis`, `feature/hien-robustness`). Tách nhánh nhỏ theo từng đầu việc và merge sớm để hạn chế xung đột code.
4. Luôn kéo bản mới nhất của `develop` trước khi tách nhánh mới hoặc mở PR:

```powershell
git checkout develop
git pull origin develop
git checkout -b feature/<ten>-<chuc-nang>
```

## 2. Quy ước viết Commit (Conventional Commits)

Dùng tiếng Việt có dấu theo mẫu:

```text
<loại>(<phạm-vi>): <mô tả ngắn gọn bằng tiếng Việt có dấu> (#M<x>.<y>)
```

Hậu tố `(#M<x>.<y>)` gắn với một trong 15 tiêu chí chấm điểm khi commit thuộc phần cài đặt, kiểm thử hoặc báo cáo (ví dụ `(#M1.2)`, `(#M2.1)`).

| Loại | Ý nghĩa | Ví dụ chuẩn |
| --- | --- | --- |
| `feat` | Thêm tính năng hoặc thuật toán mới | `feat(preprocessing): cài đặt hàm tiền xử lý ảnh viết tay thực tế (#M1.2)` |
| `fix` | Sửa lỗi chương trình hoặc sai lệch dữ liệu | `fix(dataset): sửa lỗi trùng mã sample_id giữa tập train và val (#M2.1)` |
| `docs` | Cập nhật báo cáo, tài liệu, sơ đồ, README, worklog | `docs(cuong): cập nhật khảo sát histogram và sơ đồ pipeline (#M1.1)` |
| `refactor` | Tối ưu hoặc tái cấu trúc code (không đổi chức năng) | `refactor(models): tách hàm khởi tạo khối Conv-BN dùng chung (#M1.4)` |
| `test` | Thêm hoặc cập nhật kiểm thử tự động trong `tests/` | `test(preprocessing): bổ sung kiểm thử từ chối ảnh trắng (#M1.2)` |
| `data` | Cập nhật chỉ số chia tập dữ liệu hoặc danh sách ảnh thực tế | `data(splits): lưu chỉ số chia tập MNIST 54k/6k/10k với seed 42 (#M2.1)` |
| `chore` | Cấu hình Docker, `requirements.txt`, `.gitignore` | `chore(docker): bổ sung streamlit-drawable-canvas vào requirements` |

Khi sửa nhiều lần cho cùng một phần việc nhỏ chưa push lên remote, ưu tiên gộp commit (`git commit --amend` hoặc squash) để lịch sử Git gọn. Không commit `.env`, dữ liệu thô (`data/raw/`), tệp mô hình nặng (`*.keras`, `*.h5`), `.venv/` hay `__pycache__/`.

## 3. Quy tắc Pull Request và phối hợp nhóm

1. Chạy kiểm thử tự động trước khi mở PR vào `develop` (`pytest -v` hoặc `docker compose run --rm app pytest -v`), yêu cầu `0 failed`.
2. Mô tả PR ghi rõ mã tiêu chí liên quan, các tệp thay đổi, kết quả kiểm tra theo [tests/ke-hoach-kiem-thu.md](tests/ke-hoach-kiem-thu.md) và xác nhận đã cập nhật `members/<HoTenSV>/worklog.md`.
3. Cần ít nhất 1 thành viên khác review trước khi merge vào `develop`.
4. Khi sửa các tệp dùng chung (`src/config.py`, `docs/quy-uoc-ky-thuat.md`, `requirements.txt`, `Dockerfile`), cần cả 2 thành viên còn lại xác nhận trước khi merge.
5. Chỉ chuyển trạng thái sang hoàn thành trong `docs/tien-do.csv` sau khi bên nhận bàn giao đã kiểm tra đạt và có đường dẫn minh chứng.

## 4. Cách chạy mã nguồn và import Python

Luôn chạy lệnh từ thư mục gốc `handwritten_digit/` và dùng import tuyệt đối từ gói `src`:

```python
from src.config import INPUT_SHAPE, SEED
from src.data.dataset import load_dataset
from src.data.preprocessing import preprocess_mnist, preprocess_external_image
from src.data.augmentation import augment_image
from src.models.baseline_model import build_baseline_model
```

Chạy các chương trình Python bằng cờ `-m`:

```powershell
python -m src.training.train_baseline
python -m src.training.train_improved
```

Chạy giao diện demo Streamlit:

```powershell
streamlit run src/app/streamlit_app.py
# Hoặc qua Docker:
docker compose up --build
```

## 5. Quy chuẩn viết mã nguồn (Clean Code)

1. Không viết chú thích (`#` hay docstring) trong mã nguồn Python (`.py`). Đặt tên module, lớp, hàm, biến rõ nghĩa, kèm type hints và tách hàm ngắn gọn theo nguyên lý đơn trách nhiệm (SRP) để mã nguồn tự giải thích.
2. Tổ chức mã nguồn theo 3 tầng tương đương MVC: Tầng Model (`src/data/`, `src/models/`), Tầng Service/Controller (`src/training/`, `src/evaluation/`, `src/app/predict.py`) và Tầng View (`src/app/streamlit_app.py` chỉ hiển thị và gọi `predict.py`).
3. Sau mỗi đầu việc, chạy `docker compose run --rm app pytest -v`, ghi rõ số ca đạt và bỏ qua rồi commit theo mục 2 khi có `0 failed`. Cập nhật nhật ký cá nhân và `docs/tien-do.csv`.
4. Mọi thông báo hiển thị trên giao diện hoặc lỗi đầu vào phải ngắn gọn, tự nhiên (5 đến 10 từ), tránh thuật ngữ kỹ thuật khó hiểu.

## 6. Quyền phụ trách theo thư mục và module

| Đường dẫn | Người phụ trách chính | Ghi chú phối hợp |
| --- | --- | --- |
| `src/config.py` | Cả nhóm thống nhất | Thay đổi phải báo cả nhóm trước |
| `src/data/preprocessing.py`, `src/data/augmentation.py`, `src/evaluation/evaluate.py` | Kim Cương (SV1) | Bàn giao giao diện hàm sớm cho Hiếu và Hiền |
| `src/data/dataset.py`, `src/data/mnist_csv.py`, `src/data/splits.py`, `src/data/external.py`, `src/data/image_input.py` | Minh Hiếu (SV2) | Bàn giao bộ chia MNIST và 10 ảnh mẫu trước (T1 N2) |
| `src/models/baseline_model.py`, `src/training/train_baseline.py`, `src/evaluation/error_analysis.py`, `src/evaluation/visualize.py` | Minh Hiếu (SV2) | Huấn luyện CNN cơ bản, phân tích lỗi và vẽ biểu đồ |
| `src/models/improved_model.py`, `src/training/train_improved.py`, `src/evaluation/compare.py`, `src/evaluation/robustness.py`, `src/app/` | Thanh Hiền (SV3) | Dùng chung `data/splits/` và `preprocessing.py` |
| `tests/test_preprocessing.py` | Kim Cương (SV1) | Chạy bằng `pytest -v` |
| `tests/test_dataset_baseline.py`, `tests/test_mnist_csv.py`, `tests/test_external.py`, `tests/test_image_input.py` | Minh Hiếu (SV2) | Kiểm tra dữ liệu, đầu vào và mô hình cơ bản |
| `tests/test_improved_predict.py` | Thanh Hiền (SV3) | Chạy bằng `pytest -v` |
| `members/TranDangThiKimCuong/` | Kim Cương (SV1) | Tài liệu nghiên cứu và `worklog.md` |
| `members/NguyenMinhHieu/` | Minh Hiếu (SV2) | Tài liệu nghiên cứu và `worklog.md` |
| `members/LeNguyenThanhHien/` | Thanh Hiền (SV3) | Tài liệu nghiên cứu và `worklog.md` |
| `docs/diagrams/` | Cả nhóm | Lưu `.drawio` gốc và xuất ảnh vào `images/` |
| `data/`, `models/baseline/`, `results/analysis/`, `results/figures/` | Minh Hiếu (SV2) | Quản lý chia tập và biểu đồ chuẩn hóa |
| `results/runs/` | Kim Cương (SV1) | Xuất theo mẫu `results/templates/*.csv` |
| `models/improved/`, `results/comparisons/`, `results/demo/` | Thanh Hiền (SV3) | So sánh với baseline và lưu minh chứng demo |
| `docs/doi-chieu-yeu-cau.md`, `docs/tai-lieu-tham-khao.md` | Thanh Hiền tổng hợp, Minh Hiếu quản lý nguồn, Kim Cương rà soát hình thức | Đối chiếu đủ 15 tiêu chí và 5 yêu cầu bắt buộc |
