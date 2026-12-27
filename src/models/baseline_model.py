from __future__ import annotations

from typing import TYPE_CHECKING

from src.config import INPUT_SHAPE, NUM_CLASSES

if TYPE_CHECKING:
    from tensorflow.keras import Model


def build_baseline_model(
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
) -> Model:
    raise NotImplementedError("Mô hình CNN cơ bản chưa được cài đặt.")
