"""Kiểm thử tự động cho module dữ liệu và CNN cơ bản (SV2 - Minh Hiếu)."""

import pytest

from src.config import SEED, TEST_SIZE, TRAIN_SIZE, VALIDATION_SIZE
from src.data.dataset import load_dataset
from src.models.baseline_model import build_baseline_model


def test_split_config_constants() -> None:
    """Kiểm tra hằng số chia tập MNIST đúng 54.000 / 6.000 / 10.000 và seed 42."""
    assert SEED == 42
    assert TRAIN_SIZE == 54000
    assert VALIDATION_SIZE == 6000
    assert TEST_SIZE == 10000


@pytest.mark.skip(reason="Bỏ skip sau khi SV2 triển khai load_dataset()")
def test_load_dataset_splits_and_disjoint_ids() -> None:
    """Các tập train/val/test đúng số lượng và không trùng mã mẫu."""
    data = load_dataset(seed=SEED)
    assert set(data.keys()) == {"train", "val", "test"}
    train_x, _, train_ids = data["train"]
    val_x, _, val_ids = data["val"]
    test_x, _, test_ids = data["test"]

    assert len(train_x) == TRAIN_SIZE
    assert len(val_x) == VALIDATION_SIZE
    assert len(test_x) == TEST_SIZE
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)


@pytest.mark.skip(reason="Bỏ skip sau khi SV2 triển khai build_baseline_model()")
def test_baseline_model_output_shape() -> None:
    """Mô hình CNN cơ bản trả về phân phối xác suất shape (N, 10)."""
    import numpy as np

    model = build_baseline_model()
    preds = model.predict(np.zeros((2, 28, 28, 1), dtype=np.float32), verbose=0)
    assert preds.shape == (2, 10)
    assert np.allclose(preds.sum(axis=1), 1.0, atol=1e-5)
