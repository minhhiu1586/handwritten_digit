from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tensorflow.keras import Model


def evaluate_model(model: Model, samples: Any, run_id: str) -> dict[str, Any]:
    raise NotImplementedError("Chức năng đánh giá mô hình chưa được cài đặt.")
