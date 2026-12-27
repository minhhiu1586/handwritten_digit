from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tensorflow.keras import Model


def predict_digit(image: Any, model: Model) -> dict[str, Any]:
    raise NotImplementedError("Chức năng dự đoán chữ số chưa được cài đặt.")
