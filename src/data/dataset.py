from __future__ import annotations

import csv
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np

from src.config import (
    EXTERNAL_DATA_DIR,
    EXTERNAL_MANIFEST_PATH,
    EXTERNAL_SPLITS,
    MNIST_CACHE_PATH,
    NUM_CLASSES,
    RAW_DATA_DIR,
    SEED,
    SPLITS_DIR,
    VALIDATION_SIZE,
)
from src.data.external import iter_external_samples
from src.data.mnist_csv import MnistArrays, read_kaggle_mnist
from src.data.splits import class_counts, create_or_load_splits

DatasetSplit = tuple[np.ndarray, np.ndarray, list[str]]


class SampleRecord(TypedDict):
    sample_id: str
    label: int
    split: str
    filename: str


def load_raw_mnist(raw_dir: Path = RAW_DATA_DIR) -> MnistArrays:
    cache_path = MNIST_CACHE_PATH if raw_dir == RAW_DATA_DIR else None
    return read_kaggle_mnist(raw_dir / "mnist", cache_path)


def _validate_classes(labels: np.ndarray, split_name: str) -> None:
    if not np.array_equal(np.unique(labels), np.arange(NUM_CLASSES)):
        raise ValueError(f"Tập {split_name} cần đủ các nhãn từ 0 đến 9")


def _training_subset(
    images: np.ndarray, labels: np.ndarray, indices: np.ndarray
) -> DatasetSplit:
    sample_ids = [f"mnist_train_{index:05d}" for index in indices]
    return images[indices], labels[indices], sample_ids


def load_dataset(
    seed: int = SEED,
    raw_dir: Path = RAW_DATA_DIR,
    splits_dir: Path = SPLITS_DIR,
) -> dict[str, DatasetSplit]:
    x_train_full, y_train_full, x_test, y_test = load_raw_mnist(raw_dir=raw_dir)
    _validate_classes(y_train_full, "train_full")
    _validate_classes(y_test, "test")

    train_idx, val_idx = create_or_load_splits(
        labels=y_train_full,
        seed=seed,
        val_size=VALIDATION_SIZE,
        splits_dir=splits_dir,
    )

    test_ids = [f"mnist_test_{i:05d}" for i in range(len(x_test))]

    return {
        "train": _training_subset(x_train_full, y_train_full, train_idx),
        "val": _training_subset(x_train_full, y_train_full, val_idx),
        "test": (x_test, y_test, test_ids),
    }


def get_class_distribution(dataset: dict[str, DatasetSplit]) -> dict[str, dict[int, int]]:
    return {name: class_counts(labels) for name, (_, labels, _) in dataset.items()}


def _write_sample_manifest(path: Path, records: list[SampleRecord]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "label", "split", "filename"])
        writer.writeheader()
        writer.writerows(records)


def export_sample_images(
    dataset: dict[str, DatasetSplit],
    output_dir: Path = SPLITS_DIR / "samples",
    split_name: str = "train",
) -> list[SampleRecord]:
    output_dir.mkdir(parents=True, exist_ok=True)
    images, labels, sample_ids = dataset[split_name]

    records: list[SampleRecord] = []
    for digit in range(NUM_CLASSES):
        indices = np.where(labels == digit)[0]
        if len(indices) == 0:
            raise ValueError(f"Không có ảnh mẫu cho chữ số {digit}")
        idx = int(indices[0])
        sample_id = sample_ids[idx]
        filename = f"digit_{digit}_{sample_id}.png"
        if not cv2.imwrite(str(output_dir / filename), images[idx]):
            raise OSError(f"Không lưu được ảnh mẫu {filename}")
        records.append(
            {
                "sample_id": sample_id,
                "label": digit,
                "split": split_name,
                "filename": filename,
            }
        )

    _write_sample_manifest(output_dir / "samples_manifest.csv", records)
    return records


def load_external_dataset(
    manifest_path: Path = EXTERNAL_MANIFEST_PATH,
    base_dir: Path = EXTERNAL_DATA_DIR,
    split_filter: str | None = None,
) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    if split_filter is not None and split_filter not in EXTERNAL_SPLITS:
        raise ValueError("Chỉ chọn tập dev hoặc eval")

    images: list[np.ndarray] = []
    labels: list[int] = []
    sample_ids: list[str] = []

    for sample, image in iter_external_samples(manifest_path, base_dir):
        if split_filter is None or sample.split == split_filter:
            images.append(image)
            labels.append(sample.label)
            sample_ids.append(sample.sample_id)

    return images, np.asarray(labels, dtype=np.int64), sample_ids


def main() -> None:
    dataset = load_dataset(seed=SEED)
    distribution = get_class_distribution(dataset)
    samples = export_sample_images(dataset)

    print("Hoàn tất chuẩn bị dữ liệu MNIST:")
    for split_name in ("train", "val", "test"):
        images, _, _ = dataset[split_name]
        print(f"  {split_name:5s}: {len(images):6d} ảnh | shape={images.shape} | dtype={images.dtype}")
        print(f"  Phân bố 0..9: {distribution[split_name]}")
    print(f"Chỉ số chia tập: {SPLITS_DIR}")
    print(f"Ảnh mẫu ({len(samples)} ảnh): {SPLITS_DIR / 'samples'}")


if __name__ == "__main__":
    main()
