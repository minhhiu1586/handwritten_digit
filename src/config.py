"""Tham số cấu hình dùng chung cho toàn bộ dự án.

Mọi thay đổi trong tệp này cần được cả 3 thành viên (Kim Cương, Minh Hiếu, Thanh Hiền)
thống nhất trước khi merge vào nhánh develop/main.
"""

from pathlib import Path

# Đường dẫn gốc dự án
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Thư mục dữ liệu
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MNIST_CACHE_PATH = DATA_DIR / "processed" / "mnist.npz"
MNIST_DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/oddrationale/mnist-in-csv"
MNIST_CSV_SHA256 = {
    "mnist_train.csv": "06e64b0bf65de89c522348319ce5f63f43fb1cb40e1ce3c2ff43c1d3b8a0e14c",
    "mnist_test.csv": "c5adfcc9ce29069f8a988a6af1dcdc009bba975d2c98a52233661f79d880292b",
}
SPLITS_DIR = DATA_DIR / "splits"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
EXTERNAL_MANIFEST_PATH = EXTERNAL_DATA_DIR / "manifest.csv"
EXTERNAL_WRITERS = ("NguyenMinhHieu", "TranDangThiKimCuong", "LeNguyenThanhHien")
EXTERNAL_SPLITS = ("dev", "eval")

# Thư mục mô hình
MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_MODEL_DIR = MODELS_DIR / "baseline"
IMPROVED_MODEL_DIR = MODELS_DIR / "improved"
BASELINE_MODEL_PATH = BASELINE_MODEL_DIR / "baseline.keras"
IMPROVED_MODEL_PATH = IMPROVED_MODEL_DIR / "improved.keras"

# Thư mục kết quả thực nghiệm và hình ảnh báo cáo
RESULTS_DIR = PROJECT_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
ANALYSIS_DIR = RESULTS_DIR / "analysis"
COMPARISONS_DIR = RESULTS_DIR / "comparisons"
DEMO_DIR = RESULTS_DIR / "demo"
FIGURES_DIR = RESULTS_DIR / "figures"
TEMPLATES_DIR = RESULTS_DIR / "templates"
DOCS_DIR = PROJECT_ROOT / "docs"

# Quy ước dữ liệu & ảnh đầu vào CNN (TensorFlow/Keras)
IMAGE_SIZE = 28
NUM_CHANNELS = 1
INPUT_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, NUM_CHANNELS)
NUM_CLASSES = 10
PIXEL_DTYPE = "float32"

# Quy ước chia tập dữ liệu MNIST
SEED = 42
TRAIN_SIZE = 54000
VALIDATION_SIZE = 6000
TEST_SIZE = 10000

# Tham số huấn luyện mặc định
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 15
DEFAULT_LEARNING_RATE = 1e-3
