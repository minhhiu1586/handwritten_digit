"""Nguyễn Minh Hiếu (SV2) | Mục 1.3 | Khung triển khai.

Kiến trúc CNN cơ bản (V0):
Input (28x28x1) -> Conv2D(32, 3x3, ReLU) -> MaxPooling2D(2x2)
-> Conv2D(64, 3x3, ReLU) -> MaxPooling2D(2x2)
-> Flatten -> Dense(128, ReLU) -> Dense(10, Softmax).
"""

from typing import Any

from src.config import INPUT_SHAPE, NUM_CLASSES


def build_baseline_model(
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
) -> Any:
    """Khởi tạo và trả về mô hình Keras CNN cơ bản (V0)."""
    raise NotImplementedError("SV2 (Minh Hiếu) sẽ triển khai hàm build_baseline_model().")
