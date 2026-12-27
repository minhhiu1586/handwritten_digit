import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from src.config import (
    IMAGE_SIZE,
    MNIST_CSV_SHA256,
    MNIST_DOWNLOAD_URL,
    NUM_CLASSES,
    RAW_DATA_DIR,
    TEST_SIZE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
)

MnistArrays = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _verify_sources(directory: Path) -> None:
    for name, expected in MNIST_CSV_SHA256.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu tệp dữ liệu {name}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Tệp {name} khác bản Kaggle của nhóm")


def _download_mnist(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        staging = Path(temporary)
        archive = staging / "mnist.zip"
        try:
            with urlopen(MNIST_DOWNLOAD_URL, timeout=60) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)
            with ZipFile(archive) as dataset:
                for name in MNIST_CSV_SHA256:
                    dataset.extract(name, staging)
        except (OSError, BadZipFile, KeyError) as error:
            raise RuntimeError("Hãy tải MNIST theo hướng dẫn trong data/README.md") from error
        _verify_sources(staging)
        for name in MNIST_CSV_SHA256:
            (staging / name).replace(directory / name)


def _validate_batch(batch: pd.DataFrame, columns: list[str], path: Path) -> np.ndarray:
    if batch.columns.tolist() != columns or not isinstance(batch.index, pd.RangeIndex):
        raise ValueError(f"Cấu trúc tệp {path.name} không đúng")
    values = batch.to_numpy()
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("Dữ liệu MNIST phải là số nguyên")
    if np.any((values[:, 0] < 0) | (values[:, 0] >= NUM_CLASSES)):
        raise ValueError("Nhãn MNIST phải từ 0 đến 9")
    pixels = values[:, 1:]
    if pixels.size and (pixels.min() < 0 or pixels.max() > 255):
        raise ValueError("Điểm ảnh phải từ 0 đến 255")
    return values


def _read_csv(path: Path, count: int) -> tuple[np.ndarray, np.ndarray]:
    positions = range(1, IMAGE_SIZE + 1)
    columns = ["label", *(f"{row}x{col}" for row in positions for col in positions)]
    images = np.empty((count, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    labels = np.empty(count, dtype=np.int64)
    start = 0
    with pd.read_csv(path, chunksize=4096) as batches:
        for batch in batches:
            end = start + len(batch)
            if end > count:
                raise ValueError(f"Số ảnh trong {path.name} không đúng")
            values = _validate_batch(batch, columns, path)
            labels[start:end] = values[:, 0]
            images[start:end] = values[:, 1:].reshape(-1, IMAGE_SIZE, IMAGE_SIZE)
            start = end
    if start != count:
        raise ValueError(f"Số ảnh trong {path.name} không đúng")
    return images, labels


def _valid_cache_split(images: np.ndarray, labels: np.ndarray, count: int) -> bool:
    return (
        images.shape == (count, IMAGE_SIZE, IMAGE_SIZE)
        and images.dtype == np.uint8
        and labels.shape == (count,)
        and labels.dtype == np.int64
        and bool(np.all((labels >= 0) & (labels < NUM_CLASSES)))
    )


def _read_cache(path: Path, source_id: str) -> MnistArrays | None:
    try:
        with np.load(path, allow_pickle=False) as saved:
            if saved["source_id"].item() != source_id:
                return None
            x_train, y_train = saved["x_train"], saved["y_train"]
            x_test, y_test = saved["x_test"], saved["y_test"]
            if not _valid_cache_split(x_train, y_train, TRAIN_SIZE + VALIDATION_SIZE):
                return None
            if not _valid_cache_split(x_test, y_test, TEST_SIZE):
                return None
            return x_train, y_train, x_test, y_test
    except (OSError, ValueError, KeyError, EOFError, BadZipFile, TypeError):
        return None


def _write_cache(path: Path, source_id: str, arrays: MnistArrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x_train, y_train, x_test, y_test = arrays
    with TemporaryDirectory(dir=path.parent) as temporary:
        pending = Path(temporary) / "mnist.npz"
        np.savez_compressed(
            pending,
            source_id=source_id,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
        )
        pending.replace(path)


def read_kaggle_mnist(directory: Path, cache_path: Path | None) -> MnistArrays:
    if directory == RAW_DATA_DIR / "mnist" and not any(
        (directory / name).exists() for name in MNIST_CSV_SHA256
    ):
        _download_mnist(directory)
    _verify_sources(directory)
    source_id = ":".join(MNIST_CSV_SHA256.values())
    if cache_path is not None and cache_path.is_file():
        cached = _read_cache(cache_path, source_id)
        if cached is not None:
            return cached

    x_train, y_train = _read_csv(directory / "mnist_train.csv", TRAIN_SIZE + VALIDATION_SIZE)
    x_test, y_test = _read_csv(directory / "mnist_test.csv", TEST_SIZE)
    arrays = x_train, y_train, x_test, y_test
    if cache_path is not None:
        _write_cache(cache_path, source_id, arrays)
    return arrays
