"""Kiểm thử tự động cho CNN cải tiến, độ bền vững và dự đoán (SV3 - Thanh Hiền)."""

import pytest

from src.app.predict import predict_digit
from src.evaluation.robustness import generate_perturbed_samples
from src.models.improved_model import build_improved_model


@pytest.mark.skip(reason="Bỏ skip sau khi SV3 triển khai build_improved_model()")
def test_improved_model_output_shape() -> None:
    """Mô hình CNN cải tiến trả về phân phối xác suất shape (N, 10)."""
    import numpy as np

    model = build_improved_model({"version": "V2", "dropout": 0.3, "batch_norm": True})
    preds = model.predict(np.zeros((2, 28, 28, 1), dtype=np.float32), verbose=0)
    assert preds.shape == (2, 10)


@pytest.mark.skip(reason="Bỏ skip sau khi SV3 triển khai generate_perturbed_samples()")
def test_robustness_perturbed_samples_deterministic() -> None:
    """Bộ ảnh biến đổi cố định phải tái lập được cùng kết quả khi dùng cùng seed."""
    import numpy as np

    sample = np.zeros((3, 28, 28, 1), dtype=np.float32)
    out1 = generate_perturbed_samples(sample, seed=42)
    out2 = generate_perturbed_samples(sample, seed=42)
    assert out1.keys() == out2.keys()


@pytest.mark.skip(reason="Bỏ skip sau khi SV3 triển khai predict_digit()")
def test_predict_digit_interface() -> None:
    """Đảm bảo hàm predict_digit nhận diện đúng giao diện trả về."""
    assert callable(predict_digit)
