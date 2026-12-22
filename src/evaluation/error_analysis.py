"""Nguyễn Minh Hiếu (SV2) | Mục 2.3 | Khung triển khai.

Phân tích lỗi nhận dạng từ predictions.csv do Kim Cương xuất:
- Lập ma trận nhầm lẫn 10x10 (hàng: nhãn thật, cột: dự đoán).
- Xác định các cặp chữ số hay nhầm, trích xuất ảnh lỗi theo sample_id và xuất vào results/analysis/.
"""

from pathlib import Path
from typing import Any


def analyze_errors(predictions_csv: Path, output_dir: Path) -> dict[str, Any]:
    """Phân tích các trường hợp nhận dạng đúng/sai và sinh ma trận nhầm lẫn."""
    raise NotImplementedError("SV2 (Minh Hiếu) sẽ triển khai hàm analyze_errors().")
