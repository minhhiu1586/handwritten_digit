import numpy as np
import pytest

from src.config import IMAGE_SIZE, INPUT_SHAPE, NUM_CLASSES, SEED
from src.data.augmentation import augment_image
from src.data.preprocessing import preprocess_external_image, preprocess_mnist


def test_config_constants_for_preprocessing() -> None:
    assert IMAGE_SIZE == 28
    assert INPUT_SHAPE == (28, 28, 1)
    assert NUM_CLASSES == 10


@pytest.mark.skip(reason="Chờ triển khai preprocess_mnist")
def test_preprocess_mnist_shape_and_range() -> None:
    dummy = np.zeros((4, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    dummy[:, :, IMAGE_SIZE // 2] = 255
    out = preprocess_mnist(dummy)
    assert out.shape == (4, *INPUT_SHAPE)
    assert out.dtype == np.float32
    assert out.min() == 0.0 and out.max() == 1.0


@pytest.mark.skip(reason="Chờ triển khai preprocess_external_image")
def test_preprocess_external_image_rejects_blank() -> None:
    blank = np.full((100, 100, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError):
        preprocess_external_image(blank)


@pytest.mark.skip(reason="Chờ triển khai augment_image")
def test_augment_image_preserves_shape() -> None:
    image = np.zeros(INPUT_SHAPE, dtype=np.float32)
    image[:, IMAGE_SIZE // 2] = 1.0
    augmented = augment_image(image, seed=SEED)
    assert augmented.shape == INPUT_SHAPE
    assert augmented.dtype == np.float32
    assert 0.0 <= augmented.min() <= augmented.max() <= 1.0
