"""Lê Nguyễn Thanh Hiền (SV3) | Mục 1.4 | Khung triển khai.

Kiến trúc CNN cải tiến kế thừa từ CNN cơ bản (V0) theo các phiên bản có kiểm soát:
- V0: CNN cơ bản của Minh Hiếu
- V1: V0 + Dropout
- V2: V1 + Batch Normalization
- V3: V2 + Data Augmentation của Kim Cương
"""

from typing import Any

from src.config import INPUT_SHAPE, NUM_CLASSES


def build_improved_model(
    config: dict[str, Any] | None = None,
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
) -> Any:
    """Khởi tạo mô hình Keras CNN cải tiến theo cấu hình phiên bản (V1/V2/V3)."""
    raise NotImplementedError("SV3 (Thanh Hiền) sẽ triển khai hàm build_improved_model().")
