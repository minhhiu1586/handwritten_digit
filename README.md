<div align="center">

# Nhận dạng chữ số viết tay (Handwritten Digit Recognition)

**Đồ án cuối kỳ môn Xử lý ảnh số (Đề tài 21: Nhận dạng chữ số viết tay MNIST và đánh giá mở rộng EMNIST Letters)**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-2.17-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.10-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-8.3-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

[Tổng quan](#1-tổng-quan-dự-án) | [Pipeline & Sơ đồ](#2-kiến-trúc-pipeline-và-sơ-đồ-thiết-kế) | [Công nghệ](#3-công-nghệ-và-thư-viện-sử-dụng) | [Cấu trúc thư mục](#4-cấu-trúc-thư-mục) | [Cài đặt & Chạy](#5-hướng-dẫn-cài-đặt-và-chạy-cục-bộ) | [Tài liệu & Tiến độ](#6-tài-liệu-dự-án-và-tiến-độ)

</div>

## Thông tin học phần và thành viên nhóm

- Học phần: Xử lý ảnh số (`DIPR430685`)
- Mã lớp: `261DIPR430685_01`
- Giảng viên hướng dẫn: ThS. Phù Khắc Anh
- Đề tài: 21, Nhận dạng chữ viết tay (Handwritten Digit/Character Recognition)

| Mã SV | Họ và tên | Vai trò | Mảng phụ trách chính | Tiêu chí | Điểm | Nhật ký |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| `24110173` | [Trần Đặng Thị Kim Cương](members/TranDangThiKimCuong/README.md) | SV1 | Xử lý ảnh, tiền xử lý, tăng cường dữ liệu và đánh giá thực nghiệm | `1.1`, `1.2`, `2.2`, `3.2`, `3.5` | 105 | [worklog.md](members/TranDangThiKimCuong/worklog.md) |
| `24110211` | [Nguyễn Minh Hiếu](members/NguyenMinhHieu/README.md) | SV2 | Dữ liệu, mô hình CNN cơ bản, phân tích lỗi và trực quan hóa | `1.3`, `2.1`, `2.3`, `3.3`, `3.4` | 115 | [worklog.md](members/NguyenMinhHieu/worklog.md) |
| `24110210` | [Lê Nguyễn Thanh Hiền](members/LeNguyenThanhHien/README.md) | SV3 | Cải tiến CNN, giao diện demo, độ bền vững và tổng hợp báo cáo | `1.4`, `1.5`, `2.4`, `2.5`, `3.1` | 110 | [worklog.md](members/LeNguyenThanhHien/worklog.md) |

Xem kế hoạch phân công chi tiết tại [docs/phan-cong.md](docs/phan-cong.md).

## 1. Tổng quan dự án

Dự án xây dựng pipeline xử lý ảnh và mạng nơ-ron tích chập (CNN) để phân loại chữ số viết tay từ 0 đến 9 trên tập MNIST (70.000 ảnh) cùng bộ ảnh chữ viết tay thực tế do 3 thành viên tự thu thập.

| Phần theo phiếu điểm | Nội dung áp dụng cho đề tài nhận dạng chữ số viết tay | Phụ trách và sản phẩm chính |
| :--- | :--- | :--- |
| 1. Giải pháp và cài đặt xử lý ảnh (`1.1` đến `1.5`, 110 điểm) | Phân tích đặc điểm ảnh đầu vào và dựng sơ đồ pipeline 2 nhánh (`1.1`); cài đặt tiền xử lý (chuyển xám, lọc Gaussian, phân ngưỡng Otsu/Adaptive, đảo nền, cắt giữ tỷ lệ, căn giữa `28 x 28`, chuẩn hóa `[0, 1]`) và Data Augmentation có minh họa trước/sau (`1.2`); cài đặt CNN cơ bản V0 (`1.3`); cải tiến lần lượt với Dropout, Batch Normalization, Augmentation (`1.4`); xây dựng demo Streamlit nạp ảnh, chụp camera, vẽ trực tiếp, hiển thị ảnh trung gian và xác suất 10 lớp (`1.5`). | SV1 (`src/data/preprocessing.py`, `augmentation.py`), SV2 (`src/models/baseline_model.py`, `train_baseline.py`), SV3 (`src/models/improved_model.py`, `train_improved.py`, `src/app/`) |
| 2. Thực nghiệm và đánh giá (`2.1` đến `2.5`, 110 điểm) | Chuẩn bị MNIST (`54.000 train / 6.000 val / 10.000 test`, `SEED=42`), thống kê phân bố lớp và quản lý ảnh thực tế (`2.1`); đo Accuracy, Precision, Recall, F1 theo lớp/macro và thời gian dự đoán trên cùng chương trình (`2.2`); lập ma trận nhầm lẫn `10 x 10`, trích ảnh đúng/sai và phân tích nguyên nhân (`2.3`); so sánh trực tiếp CNN cải tiến với baseline và giữa các kỹ thuật tiền xử lý (`2.4`); đánh giá độ bền vững theo xoay, nhiễu, mờ, lệch vị trí, ảnh thực tế và phân tích mở rộng EMNIST Letters 26 lớp (`2.5`). | SV2 (`src/data/dataset.py`, `error_analysis.py`), SV1 (`src/evaluation/evaluate.py`, `results/runs/`), SV3 (`src/evaluation/compare.py`, `robustness.py`) |
| 3. Báo cáo đồ án (`3.1` đến `3.5`, 110 điểm) | Tổng hợp đầy đủ 8 chương bắt buộc, tối thiểu 40 trang không tính phụ lục, có pseudo-code hoặc mô tả thuật toán (`3.1`); ghi lại quá trình khảo sát, thử nghiệm và lựa chọn giải pháp (`3.2`); chuẩn hóa hình minh họa từng bước, sơ đồ, biểu đồ đường học Loss/Accuracy, Feature Map (`3.3`); quản lý trích dẫn và tài liệu tham khảo chuẩn IEEE (`3.4`); rà soát hình thức trình bày và tính học thuật (`3.5`). | SV3 (`03-de-cuong.md`, `docs/doi-chieu-yeu-cau.md`), SV1 (`02-nhat-ky.md`, `03-ra-soat.md`), SV2 (`visualize.py`, `results/figures/`, `docs/tai-lieu-tham-khao.md`) |

## 2. Kiến trúc pipeline và sơ đồ thiết kế

Các sơ đồ thiết kế chi tiết đang được nhóm vẽ bằng `draw.io` trong [docs/diagrams/](docs/diagrams/README.md). Khi hoàn thành, ảnh xuất độ phân giải cao từ [docs/diagrams/images/](docs/diagrams/images/README.md) sẽ được chèn vào mục này.

| Sơ đồ dự kiến | Tệp nguồn (`.drawio`) | Phụ trách | Trạng thái |
| :--- | :--- | :---: | :---: |
| Sơ đồ pipeline tổng thể (2 nhánh đầu vào MNIST và ảnh thực tế) | `docs/diagrams/pipeline-tong-the.drawio` | SV1 (Kim Cương) | Kế hoạch (T1 N3) |
| Kiến trúc CNN cơ bản (V0) và cải tiến (V1 đến V3) | `docs/diagrams/kien-truc-cnn.drawio` | SV2 và SV3 | Kế hoạch |
| Sơ đồ luồng phối hợp toàn hệ thống | `docs/diagrams/luong-phoi-hop-he-thong.drawio` | Cả nhóm | Kế hoạch |

## 3. Công nghệ và thư viện sử dụng

| Nhóm | Công nghệ / Thư viện | Vai trò trong dự án |
| :--- | :--- | :--- |
| Ngôn ngữ và đóng gói | Python 3.11, Docker, Docker Compose | Đồng bộ môi trường chạy giữa 3 máy và máy chấm bài |
| Dữ liệu chính | [Kaggle MNIST in CSV](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv), pandas, NumPy | Đọc 70.000 ảnh chữ số và chia phân tầng bằng scikit-learn |
| Dữ liệu bổ sung và mở rộng | Ảnh viết tay của ba thành viên, [Kaggle EMNIST Letters](https://www.kaggle.com/datasets/crawford/emnist) | Đánh giá trên ảnh thực tế và phân tích khả năng mở rộng sang chữ cái |
| Học sâu | TensorFlow / Keras 2.17 (CPU) | Xây dựng, huấn luyện và lưu trữ mô hình `.keras` |
| Xử lý ảnh và dữ liệu | OpenCV (`opencv-python-headless`), Pillow, NumPy, pandas, scikit-learn | Tiền xử lý ảnh ngoài, chia tập dữ liệu, tính độ đo và xuất CSV |
| Trực quan hóa | matplotlib, seaborn | Biểu đồ phân bố lớp, đường học Accuracy/Loss, Confusion Matrix, Feature Map |
| Giao diện demo | Streamlit, `streamlit-drawable-canvas` | Tải ảnh, chụp camera, vẽ chữ số trực tiếp, xem ảnh trung gian và xác suất 10 lớp |
| Kiểm thử | `pytest` | Kiểm thử tự động hợp đồng dữ liệu, chia tập, đầu ra mô hình và dự đoán |

## 4. Cấu trúc thư mục

```text
handwritten_digit/
├── .dockerignore                     # Bỏ qua tệp không cần thiết khi build Docker image
├── .env.example                      # Biến môi trường mẫu (PYTHONPATH, PORT, SEED)
├── .gitignore                        # Bỏ qua .venv, __pycache__, data/raw, *.keras...
├── CONTRIBUTING.md                   # Nội quy nhánh Git, chuẩn commit TV có dấu & PR
├── Dockerfile                        # Đóng gói môi trường Python 3.11 + OpenCV + TF CPU
├── docker-compose.yml                # Chạy nhanh Streamlit demo (cổng 8501) hoặc train/test
├── requirements.txt                  # Khóa phiên bản thư viện dùng chung cho Docker & local
├── README.md                         # Tổng quan dự án
│
├── docs/                             # Quản lý dự án, sơ đồ và tài liệu đối chiếu báo cáo
│   ├── diagrams/                     # Sơ đồ nguồn .drawio và thư mục ảnh xuất (images/)
│   ├── phan-cong.md                  # Phân công tổng quan 15 tiêu chí & timeline 4 tuần
│   ├── ban-giao.md                   # Các mốc bàn giao và tiêu chí kiểm tra
│   ├── quy-uoc-ky-thuat.md           # Hợp đồng dữ liệu (shape, dtype, tên hàm, CSV)
│   ├── doi-chieu-yeu-cau.md          # Đối chiếu 15 tiêu chí chấm điểm và 5 yêu cầu bắt buộc
│   ├── tai-lieu-tham-khao.md         # Danh mục tài liệu tham khảo chuẩn IEEE
│   └── tien-do.csv                   # Bảng theo dõi trạng thái tiến độ toàn nhóm
│
├── members/                          # Hồ sơ nhiệm vụ, tài liệu nghiên cứu & worklog từng SV
│   ├── TranDangThiKimCuong/          # README.md, worklog.md, docs/01..03
│   ├── NguyenMinhHieu/               # README.md, worklog.md, docs/01..02
│   └── LeNguyenThanhHien/            # README.md, worklog.md, docs/01..03
│
├── src/                              # Mã nguồn chính chia theo module chức năng
│   ├── __init__.py
│   ├── config.py                     # Tham số cấu hình & đường dẫn dùng chung
│   ├── data/                         # dataset.py, mnist_csv.py, splits.py, external.py, image_input.py [SV2], preprocessing.py, augmentation.py [SV1]
│   ├── models/                       # baseline_model.py [SV2], improved_model.py [SV3]
│   ├── training/                     # train_baseline.py [SV2], train_improved.py [SV3]
│   ├── evaluation/                   # evaluate.py [SV1], error_analysis.py & visualize.py [SV2], compare.py & robustness.py [SV3]
│   └── app/                          # predict.py [SV3], streamlit_app.py [SV3]
│
├── data/                             # Quản lý dữ liệu (ảnh lớn lưu ngoài Git)
│   ├── raw/mnist/                    # Hai tệp CSV gốc từ Kaggle
│   ├── processed/                    # Bản lưu nhanh tạo từ CSV
│   ├── external/                     # Ảnh viết tay thực tế theo tên SV + manifest.csv
│   ├── splits/                       # Chỉ số train và val, giữ nguyên test chính thức
│   └── README.md
│
├── models/                           # Trọng số mô hình sau huấn luyện (.keras lưu ngoài Git)
│   ├── baseline/
│   └── improved/
│
├── tests/                            # Kiểm thử tự động (pytest) và kế hoạch kiểm thử
│   ├── README.md                     # Hướng dẫn chạy pytest & bảng nghiệm thu 15 tiêu chí
│   ├── ke-hoach-kiem-thu.md          # Các ca kiểm thử TC-01 đến TC-12
│   ├── test_preprocessing.py         # [SV1]
│   ├── test_dataset_baseline.py      # [SV2]
│   ├── test_mnist_csv.py             # [SV2]
│   ├── test_external.py              # [SV2]
│   ├── test_image_input.py           # [SV2]
│   └── test_improved_predict.py      # [SV3]
│
└── results/                          # Kết quả thực nghiệm, biểu đồ và minh chứng demo
    ├── runs/                         # Kết quả từng lần chạy (metrics.csv, predictions.csv)
    ├── analysis/                     # Kết quả phân tích lỗi và ma trận nhầm lẫn
    ├── comparisons/                  # Bảng so sánh mô hình
    ├── demo/                         # Ảnh chụp và minh chứng kiểm thử giao diện demo
    ├── figures/                      # Hình ảnh và biểu đồ chuẩn hóa cho báo cáo
    └── templates/                    # Biểu mẫu CSV chuẩn (metrics, predictions, runs)
```

## 5. Hướng dẫn cài đặt và chạy cục bộ

Xem [cách chuẩn bị dữ liệu Kaggle](data/README.md) nếu máy chưa có CSV hoặc cần tải thủ công. Lần chạy đầu sẽ tự tải khi thiếu cả hai tệp. Các lệnh huấn luyện áp dụng khi nhóm đã triển khai mô hình tương ứng.

### Chạy bằng Docker (khuyên dùng)

Cần cài sẵn Docker Desktop.

```powershell
# 1. Nghiệm thu MNIST và 10 ảnh mẫu trước khi xuất lại dữ liệu
docker compose run --rm --build app python -m pytest -q -s tests/test_dataset_baseline.py -k mnist

# 2. Kiểm kê ảnh viết tay và chạy kiểm thử
docker compose run --rm app python -m src.data.external
docker compose run --rm app pytest -v

# 3. Chạy huấn luyện trong container (trọng số và CSV tự lưu ra máy thật qua volume)
docker compose run --rm app python -m src.training.train_baseline
docker compose run --rm app python -m src.training.train_improved

# 4. Khởi chạy Streamlit tại http://localhost:8501
docker compose up
```

### Chạy trực tiếp bằng Python 3.11

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Cài đặt thư viện
pip install --upgrade pip
pip install -r requirements.txt

# 3. Chuẩn bị dữ liệu và chạy kiểm thử từ thư mục gốc
python -m pytest -q -s tests/test_dataset_baseline.py -k mnist
python -m pytest -v

# 4. Khởi chạy giao diện demo Streamlit
streamlit run src/app/streamlit_app.py

# 5. Huấn luyện mô hình (luôn chạy từ thư mục gốc bằng python -m)
python -m src.training.train_baseline
python -m src.training.train_improved
```

## 6. Tài liệu dự án và tiến độ

| Nhóm tài liệu | Liên kết | Nội dung chính |
| :--- | :--- | :--- |
| Quản lý và phân công | [phan-cong.md](docs/phan-cong.md), [ban-giao.md](docs/ban-giao.md), [tien-do.csv](docs/tien-do.csv) | Phân công 15 tiêu chí (330 điểm), mốc bàn giao 4 tuần và trạng thái thực hiện |
| Kỹ thuật và nội quy | [quy-uoc-ky-thuat.md](docs/quy-uoc-ky-thuat.md), [CONTRIBUTING.md](CONTRIBUTING.md) | Hợp đồng dữ liệu/hàm, quy tắc Git và chuẩn commit tiếng Việt có dấu |
| Sơ đồ thiết kế | [docs/diagrams/README.md](docs/diagrams/README.md) | Quản lý sơ đồ `.drawio` và ảnh xuất độ phân giải cao cho báo cáo |
| Kiểm thử | [tests/ke-hoach-kiem-thu.md](tests/ke-hoach-kiem-thu.md), [tests/README.md](tests/README.md) | 12 ca kiểm thử trọng yếu và bảng tiêu chí nghiệm thu của 3 thành viên |
| Đối chiếu và tham khảo | [docs/doi-chieu-yeu-cau.md](docs/doi-chieu-yeu-cau.md), [docs/tai-lieu-tham-khao.md](docs/tai-lieu-tham-khao.md) | Đối chiếu 15 tiêu chí chấm điểm, 5 yêu cầu bắt buộc và tài liệu tham khảo chuẩn IEEE |

### Trạng thái triển khai theo giai đoạn

| Giai đoạn | Nội dung chính | Trạng thái |
| :--- | :--- | :--- |
| Tuần 0 (Khởi tạo) | Chốt kiến trúc module `src/`, Docker, bộ kiểm thử, tài liệu phân công và nội quy Git | Hoàn thành |
| Tuần 1 (Ghép bản đầu) | Bàn giao `dataset.py` và `data/splits/` (N2), pipeline và `preprocess_mnist` (N3, N4), `baseline.keras` (N7), đề cương và khung Streamlit | Đang triển khai |
| Tuần 2 (Kiểm tra lỗi) | Tiền xử lý ảnh ngoài và Augmentation, phân tích lỗi validation, thu thập ảnh viết tay thực tế, thử nghiệm cải tiến V1 đến V3 | Kế hoạch |
| Tuần 3 (Đánh giá và độ bền) | Chốt `improved.keras`, tạo bộ ảnh biến đổi độ bền, đánh giá thống nhất và khóa bảng số liệu `run_id` | Kế hoạch |
| Tuần 4 (Hoàn thiện và bảo vệ) | Confusion Matrix, biểu đồ báo cáo, tổng hợp và rà soát học thuật, chạy thử demo trên máy khác và tổng duyệt | Kế hoạch |
