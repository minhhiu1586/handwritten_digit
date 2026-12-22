"""Kiểm thử tự động cho module tiền xử lý, tăng cường và đánh giá (SV1 - Kim Cương)."""

import pytest

from src.config import IMAGE_SIZE, INPUT_SHAPE, NUM_CLASSES
from src.data.augmentation import augment_image
from src.data.preprocessing import preprocess_external_image, preprocess_mnist


def test_config_constants_for_preprocessing() -> None:
    """Đảm bảo cấu hình kích thước ảnh và số lớp đúng quy ước."""
    assert IMAGE_SIZE == 28
    assert INPUT_SHAPE == (28, 28, 1)
    assert NUM_CLASSES == 10


@pytest.mark.skip(reason="Bỏ skip sau khi SV1 triển khai preprocess_mnist()")
def test_preprocess_mnist_shape_and_range() -> None:
    """Kiểm tra đầu ra float32 (N, 28, 28, 1) trong [0, 1] và không chia 255 hai lần."""
    import numpy as np

    dummy = np.full((4, 28, 28), 255, dtype=np.uint8)
    out = preprocess_mnist(dummy)
    assert out.shape == (4, 28, 28, 1)
    assert str(out.dtype) == "float32"
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


@pytest.mark.skip(reason="Bỏ skip sau khi SV1 triển khai preprocess_external_image()")
def test_preprocess_external_image_rejects_blank() -> None:
    """Ảnh trắng hoàn toàn (không có chữ số) phải báo ValueError."""
    import numpy as np

    blank = np.full((100, 100, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError):
        preprocess_external_image(blank)


@pytest.mark.skip(reason="Bỏ skip sau khi SV1 triển khai augment_image()")
def test_augment_image_preserves_shape() -> None:
    """Ảnh sau tăng cường vẫn giữ nguyên shape (28, 28, 1) và miền [0, 1]."""
    import numpy as np

    img = np.zeros((28, 28, 1), dtype=np.float32)
    aug = augment_image(img, seed=42)
    assert aug.shape == (28, 28, 1)
