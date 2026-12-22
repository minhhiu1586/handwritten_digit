"""Trần Đặng Thị Kim Cương (SV1) | Mục 2.2 | Khung triển khai.

Đánh giá thống nhất cả mô hình CNN cơ bản và CNN cải tiến bằng cùng một chương trình:
- Tính Accuracy, Precision, Recall, F1-score (từng lớp 0–9 và macro), ms_per_image.
- Xuất results/runs/<run_id>/metrics.csv và predictions.csv theo mẫu trong results/templates/.
"""

from typing import Any


def evaluate_model(model: Any, samples: Any, run_id: str) -> dict[str, Any]:
    """Đánh giá mô hình và lưu kết quả chỉ số + dự đoán từng ảnh theo mã ``run_id``."""
    raise NotImplementedError("SV1 (Kim Cương) sẽ triển khai hàm evaluate_model().")
