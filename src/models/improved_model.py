from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config import INPUT_SHAPE, NUM_CLASSES

if TYPE_CHECKING:
    from tensorflow.keras import Model


def build_improved_model(
    config: dict[str, Any] | None = None,
    input_shape: tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
) -> Model:
    raise NotImplementedError("Mô hình CNN cải tiến chưa được cài đặt.")
