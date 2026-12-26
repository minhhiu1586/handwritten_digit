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
SPLITS_DIR = DATA_DIR / "splits"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
EXTERNAL_MANIFEST_PATH = EXTERNAL_DATA_DIR / "manifest.csv"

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
