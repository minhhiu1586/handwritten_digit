# Nhận dạng chữ số viết tay (Handwritten Digit Recognition)

Đồ án cuối kỳ môn **Xử lý ảnh (Digital Image Processing)** — Đề tài 21: *Nhận dạng chữ viết tay (Handwritten Digit/Character Recognition)*.

Dự án xây dựng pipeline xử lý ảnh và mạng nơ-ron tích chập (CNN) bằng **TensorFlow/Keras** và **OpenCV** để phân loại chữ số viết tay `0–9` trên tập **MNIST** kết hợp kiểm thử trên ảnh viết tay thực tế, đánh giá độ bền vững và phân tích khả năng mở rộng sang **EMNIST Letters** (26 chữ cái tiếng Anh). Giao diện demo trực quan được xây dựng bằng **Streamlit** (hỗ trợ tải ảnh và vẽ trực tiếp) và đóng gói bằng **Docker**.

> **Trạng thái hiện tại:** Bộ khung kiến trúc module, kiểm thử, Docker và phân công đã sẵn sàng. Các tệp Python trong `src/` hiện là khung giao diện hàm (stub) chờ từng thành viên triển khai thuật toán và huấn luyện mô hình.

---

## Thành viên và phân công tổng thể

| Thành viên | Vai trò | Mảng phụ trách chính | Điểm | Nhật ký cá nhân |
| --- | --- | --- | :---: | --- |
| [Trần Đặng Thị Kim Cương](members/TranDangThiKimCuong/README.md) | SV1 | Xử lý ảnh, tăng cường dữ liệu và đánh giá thực nghiệm | 105 | [worklog.md](members/TranDangThiKimCuong/worklog.md) |
| [Nguyễn Minh Hiếu](members/NguyenMinhHieu/README.md) | SV2 | Dữ liệu, mô hình CNN cơ bản, phân tích lỗi và trực quan hóa | 115 | [worklog.md](members/NguyenMinhHieu/worklog.md) |
| [Lê Nguyễn Thanh Hiền](members/LeNguyenThanhHien/README.md) | SV3 | Cải tiến CNN, kiểm tra độ bền vững, giao diện demo và tổng hợp báo cáo | 110 | [worklog.md](members/LeNguyenThanhHien/worklog.md) |
| **Tổng cộng** | | **15 tiêu chí chấm điểm** | **330** | |

Xem chi tiết tại: [Phân công & Kế hoạch 4 tuần](docs/phan-cong.md) · [Mốc bàn giao](docs/ban-giao.md) · [Quy ước kỹ thuật](docs/quy-uoc-ky-thuat.md) · [Nội quy Git & Cộng tác](CONTRIBUTING.md) · [Bảng tiến độ chung](docs/tien-do.csv) · [Đối chiếu 15 tiêu chí](reports/doi-chieu.md)

---

## Kiến trúc luồng xử lý tổng thể

```text
           [SV2] src/data/dataset.py (MNIST 54k/6k/10k + Ảnh ngoài)
                                      │
                                      ▼
           [SV1] src/data/preprocessing.py (Chuẩn hóa 28×28×1, [0,1])
                                      │
                      ┌───────────────┴───────────────┐
                      ▼                               ▼
      [SV2] src/models/baseline_model.py   [SV3] src/models/improved_model.py
      [SV2] src/training/train_baseline.py [SV3] src/training/train_improved.py
                      │                               ▲
                      │                               │
                      │                    [SV1] src/data/augmentation.py
                      ▼                               ▼
           models/baseline/baseline.keras   models/improved/improved.keras
                      │                               │
                      └───────────────┬───────────────┘
                                      ▼
                    [SV1] src/evaluation/evaluate.py
                  (results/runs/<run_id>/metrics & predictions)
                                      │
                      ┌───────────────┴───────────────┐
                      ▼                               ▼
         [SV2] error_analysis.py          [SV3] compare.py
         [SV2] visualize.py               [SV3] robustness.py
                      │                               │
                      └───────────────┬───────────────┘
                                      ▼
               [SV3] src/app/predict.py + streamlit_app.py
                                      │
                                      ▼
                          Báo cáo nhóm (reports/)
```

---

## Cấu trúc thư mục

```text
handwritten_digit/
├── .gitignore                        # Bỏ qua .venv, __pycache__, data/raw, *.keras...
├── .dockerignore                     # Bỏ qua tệp không cần thiết khi build Docker image
├── Dockerfile                        # Đóng gói môi trường Python 3.11 + OpenCV + TF CPU
├── docker-compose.yml                # Chạy nhanh Streamlit demo (port 8501) hoặc lệnh train/test
├── requirements.txt                  # Khóa phiên bản thư viện dùng chung cho Docker & local
├── README.md                         # Mô tả tổng quan dự án (tệp này)
├── CONTRIBUTING.md                   # Nội quy dự án: nhánh Git, chuẩn commit TV có dấu, PR
│
├── src/                              # Mã nguồn chính chia theo module chức năng
│   ├── __init__.py
│   ├── config.py                     # Tham số cấu hình & đường dẫn dùng chung
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py                # [SV2] Tải MNIST, chia tập cố định (data/splits/), ảnh ngoài
│   │   ├── preprocessing.py          # [SV1] Tiền xử lý ảnh MNIST và ảnh viết tay thực tế
│   │   └── augmentation.py           # [SV1] Tăng cường dữ liệu (xoay, dịch, tỷ lệ)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline_model.py         # [SV2] Kiến trúc CNN cơ bản (V0)
│   │   └── improved_model.py         # [SV3] Kiến trúc CNN cải tiến (V1–V3)
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train_baseline.py         # [SV2] Huấn luyện CNN cơ bản -> models/baseline/
│   │   └── train_improved.py         # [SV3] Huấn luyện CNN cải tiến -> models/improved/
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluate.py               # [SV1] Đánh giá mô hình chuẩn -> results/runs/
│   │   ├── error_analysis.py         # [SV2] Phân tích lỗi, Confusion Matrix -> results/analysis/
│   │   ├── visualize.py              # [SV2] Biểu đồ, Feature Map -> reports/figures/
│   │   ├── robustness.py             # [SV3] Độ bền vững & phân tích mở rộng EMNIST
│   │   └── compare.py                # [SV3] So sánh các mô hình -> results/comparisons/
│   └── app/
│       ├── __init__.py
│       ├── predict.py                # [SV3] Hàm dự đoán dùng chung tiền xử lý của SV1
│       └── streamlit_app.py          # [SV3] Giao diện demo Streamlit (tải ảnh + vẽ trực tiếp)
│
├── tests/                            # Kiểm thử tự động bằng pytest
│   ├── README.md                     # Kế hoạch kiểm thử & bảng nghiệm thu 15 tiêu chí
│   ├── test_preprocessing.py         # [SV1] Kiểm thử tiền xử lý & augmentation
│   ├── test_dataset_baseline.py      # [SV2] Kiểm thử chia tập & CNN cơ bản
│   └── test_improved_predict.py      # [SV3] Kiểm thử CNN cải tiến, độ bền & dự đoán
│
├── members/                          # Hồ sơ nhiệm vụ, tài liệu nghiên cứu & worklog từng SV
│   ├── TranDangThiKimCuong/          # README.md, worklog.md, docs/01..03
│   ├── NguyenMinhHieu/               # README.md, worklog.md, docs/01..02
│   └── LeNguyenThanhHien/            # README.md, worklog.md, docs/01..03
│
├── data/
│   ├── external/                     # Ảnh viết tay thực tế theo tên SV + manifest.csv
│   ├── splits/                       # Chỉ số chia train/val/test cố định (SEED=42)
│   └── README.md
│
├── models/
│   ├── baseline/                     # Trọng số baseline.keras (lưu ngoài Git)
│   └── improved/                     # Trọng số improved.keras (lưu ngoài Git)
│
├── results/
│   ├── runs/                         # Kết quả từng lần chạy (metrics.csv, predictions.csv)
│   ├── analysis/                     # Kết quả phân tích lỗi
│   ├── comparisons/                  # Bảng so sánh mô hình
│   └── templates/                    # Biểu mẫu CSV chuẩn (metrics, predictions, runs)
│
├── docs/                             # Tài liệu quản lý dự án nhóm
│   ├── phan-cong.md                  # Phân công tổng quan, bảng 15 tiêu chí & timeline 4 tuần
│   ├── ban-giao.md                   # Các mốc bàn giao & cách kiểm tra
│   ├── quy-uoc-ky-thuat.md           # Hợp đồng dữ liệu (shape, dtype, tên hàm, CSV)
│   └── tien-do.csv                   # Theo dõi tiến độ và minh chứng
│
└── reports/                          # Báo cáo đồ án cuối kỳ
    ├── figures/                      # Hình ảnh và biểu đồ chuẩn hóa
    ├── doi-chieu.md                  # Đối chiếu 15 tiêu chí chấm điểm
    └── references.md                 # Danh mục tài liệu tham khảo (IEEE/APA)
```

---

## Hướng dẫn cài đặt và chạy dự án

### Cách 1: Chạy bằng Docker (Khuyên dùng)

Yêu cầu đã cài [Docker Desktop](https://www.docker.com/products/docker-desktop/).

```bash
# 1. Build và khởi chạy giao diện demo Streamlit tại http://localhost:8501
docker compose up --build

# 2. Chạy kiểm thử tự động trong container
docker compose run --rm app pytest -v

# 3. Chạy huấn luyện hoặc kịch bản Python bất kỳ trong container
docker compose run --rm app python -m src.training.train_baseline
docker compose run --rm app python -m src.training.train_improved
```

> Các thư mục `src/`, `data/`, `models/`, `results/`, `reports/` đã được mount volume trong `docker-compose.yml` nên trọng số sau khi train và kết quả CSV sẽ được lưu trực tiếp trên máy thật.

### Cách 2: Chạy trực tiếp bằng Python local (Python 3.11)

```bash
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Cài đặt thư viện
pip install --upgrade pip
pip install -r requirements.txt

# 3. Chạy kiểm thử tự động từ thư mục gốc
pytest -v

# 4. Chạy demo Streamlit
streamlit run src/app/streamlit_app.py

# 5. Chạy huấn luyện (luôn chạy từ thư mục gốc bằng python -m)
python -m src.training.train_baseline
python -m src.training.train_improved
```

---

## Quy tắc cộng tác

Mọi thành viên vui lòng đọc kỹ [CONTRIBUTING.md](CONTRIBUTING.md) trước khi tạo nhánh, commit mã nguồn hoặc mở Pull Request.
