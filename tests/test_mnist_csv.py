import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest

from src.data import mnist_csv
from src.data.dataset import load_raw_mnist


@pytest.fixture
def csv_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "mnist"
    directory.mkdir()
    monkeypatch.setattr(mnist_csv, "IMAGE_SIZE", 2)
    monkeypatch.setattr(mnist_csv, "TRAIN_SIZE", 1)
    monkeypatch.setattr(mnist_csv, "VALIDATION_SIZE", 1)
    monkeypatch.setattr(mnist_csv, "TEST_SIZE", 1)
    header = "label,1x1,1x2,2x1,2x2\n"
    files = {
        "mnist_train.csv": "7,0,128,255,3\n2,4,5,6,7\n",
        "mnist_test.csv": "9,7,6,5,4\n",
    }
    hashes = {}
    for name, rows in files.items():
        path = directory / name
        path.write_text(header + rows, encoding="utf-8")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(mnist_csv, "MNIST_CSV_SHA256", hashes)
    return directory


def test_kaggle_rows_keep_labels_and_pixel_order(csv_source: Path) -> None:
    x_train, y_train, x_test, y_test = load_raw_mnist(csv_source.parent)
    np.testing.assert_array_equal(x_train, [[[0, 128], [255, 3]], [[4, 5], [6, 7]]])
    np.testing.assert_array_equal(y_train, [7, 2])
    np.testing.assert_array_equal(x_test, [[[7, 6], [5, 4]]])
    np.testing.assert_array_equal(y_test, [9])
    assert x_train.dtype == x_test.dtype == np.uint8
    assert y_train.dtype == y_test.dtype == np.int64


def test_missing_csv_never_uses_keras_file(csv_source: Path) -> None:
    (csv_source / "mnist_test.csv").unlink()
    np.savez(csv_source.parent / "mnist.npz", x_train=[1])
    with pytest.raises(FileNotFoundError, match="mnist_test.csv"):
        load_raw_mnist(csv_source.parent)


def test_cache_requires_matching_sources(csv_source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = csv_source.parent / "processed" / "mnist.npz"
    first = mnist_csv.read_kaggle_mnist(csv_source, cache)
    assert cache.is_file()
    monkeypatch.setattr(mnist_csv, "_read_csv", lambda *_: pytest.fail("Unexpected CSV read"))
    for expected, actual in zip(first, mnist_csv.read_kaggle_mnist(csv_source, cache), strict=True):
        np.testing.assert_array_equal(actual, expected)
    (csv_source / "mnist_train.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="mnist_train.csv"):
        mnist_csv.read_kaggle_mnist(csv_source, cache)


def test_old_cache_is_replaced_from_csv(csv_source: Path) -> None:
    cache = csv_source.parent / "cache.npz"
    np.savez(cache, source_id="older")
    _, y_train, _, _ = mnist_csv.read_kaggle_mnist(csv_source, cache)
    np.testing.assert_array_equal(y_train, [7, 2])


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("x_train", np.zeros((2, 2, 2), dtype=np.float32)),
        ("y_train", np.zeros(2, dtype=np.float32)),
        ("x_test", np.zeros((1, 2, 2), dtype=np.float32)),
        ("y_test", np.zeros(1, dtype=np.float32)),
        ("x_train", np.zeros((2, 2, 1), dtype=np.uint8)),
        ("y_test", np.zeros((1, 1), dtype=np.int64)),
        ("y_train", np.array([-1, 2], dtype=np.int64)),
        ("y_test", np.array([10], dtype=np.int64)),
    ],
)
def test_invalid_cache_is_rebuilt(csv_source: Path, field: str, invalid: np.ndarray) -> None:
    cache = csv_source.parent / "cache.npz"
    expected = mnist_csv.read_kaggle_mnist(csv_source, cache)
    with np.load(cache) as saved:
        contents = dict(saved)
    contents[field] = invalid
    np.savez(cache, **contents)
    actual = mnist_csv.read_kaggle_mnist(csv_source, cache)
    for original, restored in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(restored, original, strict=True)
    with np.load(cache) as restored_cache:
        for key, original in zip(("x_train", "y_train", "x_test", "y_test"), expected, strict=True):
            np.testing.assert_array_equal(restored_cache[key], original, strict=True)


@pytest.mark.parametrize(
    "row",
    [
        [10, 0, 0, 0, 0],
        [-1, 0, 0, 0, 0],
        [1, 256, 0, 0, 0],
        [1, -1, 0, 0, 0],
        [1, 0.5, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 2, 0, 0, 0, 0],
    ],
)
def test_csv_rejects_invalid_values_before_cast(csv_source: Path, row: list[float]) -> None:
    path = csv_source / "mnist_test.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["label", "1x1", "1x2", "2x1", "2x2"])
        writer.writerow(row)
    with pytest.raises(ValueError):
        mnist_csv._read_csv(path, 1)


def test_csv_rejects_wrong_count_and_pixel_columns(csv_source: Path) -> None:
    path = csv_source / "mnist_test.csv"
    with pytest.raises(ValueError, match="Số ảnh"):
        mnist_csv._read_csv(path, 2)
    path.write_text("label,1x2,1x1,2x1,2x2\n9,7,6,5,4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Cấu trúc"):
        mnist_csv._read_csv(path, 1)
