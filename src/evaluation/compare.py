"""Lê Nguyễn Thanh Hiền (SV3) | Mục 2.4 | Khung triển khai.

So sánh trực tiếp CNN cải tiến với CNN cơ bản trên cùng tập dữ liệu và điều kiện:
Accuracy (chênh lệch theo điểm phần trăm), Macro F1-score, thời gian dự đoán,
dung lượng mô hình và khả năng nhận dạng ảnh thực tế; xuất vào results/comparisons/.
"""

from pathlib import Path
from typing import Any


def compare_models(baseline_metrics_csv: Path, improved_metrics_csv: Path, output_dir: Path) -> dict[str, Any]:
    """Đối chiếu kết quả hai mô hình và xuất bảng so sánh."""
    raise NotImplementedError("SV3 (Thanh Hiền) sẽ triển khai hàm compare_models().")
