import numpy as np
import pytest

from src.app.predict import predict_digit
from src.config import INPUT_SHAPE, NUM_CLASSES, SEED
from src.evaluation.robustness import generate_perturbed_samples
from src.models.improved_model import build_improved_model


@pytest.mark.skip(reason="Chờ triển khai build_improved_model")
def test_improved_model_output_shape() -> None:
    model = build_improved_model({"version": "V2", "dropout": 0.3, "batch_norm": True})
    predictions = model.predict(np.zeros((2, *INPUT_SHAPE), dtype=np.float32), verbose=0)
    assert predictions.shape == (2, NUM_CLASSES)
    np.testing.assert_allclose(predictions.sum(axis=1), 1.0, atol=1e-5)


@pytest.mark.skip(reason="Chờ triển khai generate_perturbed_samples")
def test_robustness_perturbed_samples_deterministic() -> None:
    sample = np.zeros((3, *INPUT_SHAPE), dtype=np.float32)
    sample[:, 5:20, 8:12] = 1.0
    first = generate_perturbed_samples(sample.copy(), seed=SEED)
    second = generate_perturbed_samples(sample.copy(), seed=SEED)
    assert first and first.keys() == second.keys()
    for condition, images in first.items():
        np.testing.assert_array_equal(images, second[condition], strict=True)


@pytest.mark.skip(reason="Chờ triển khai predict_digit")
def test_predict_digit_interface() -> None:
    assert callable(predict_digit)
