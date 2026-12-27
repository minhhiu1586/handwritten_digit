from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import (
    EXTERNAL_DATA_DIR,
    EXTERNAL_MANIFEST_PATH,
    IMAGE_SIZE,
    NUM_CLASSES,
    RAW_DATA_DIR,
    SEED,
    SPLITS_DIR,
    TEST_SIZE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
)

DatasetSplit = tuple[np.ndarray, np.ndarray, list[str]]
REQUIRED_MANIFEST_COLUMNS = {"sample_id", "writer_id", "label", "relative_path", "split"}


def load_raw_mnist(
    raw_dir: Path = RAW_DATA_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / "mnist.npz"

    if cache_path.exists():
        with np.load(cache_path) as cached:
            x_train_full = cached["x_train"]
            y_train_full = cached["y_train"]
            x_test = cached["x_test"]
            y_test = cached["y_test"]
    else:
        from tensorflow.keras.datasets import mnist

        (x_train_full, y_train_full), (x_test, y_test) = mnist.load_data()
        np.savez_compressed(
            cache_path,
            x_train=x_train_full,
            y_train=y_train_full,
            x_test=x_test,
            y_test=y_test,
        )

    return (
        np.asarray(x_train_full, dtype=np.uint8),
        np.asarray(y_train_full, dtype=np.int64),
        np.asarray(x_test, dtype=np.uint8),
        np.asarray(y_test, dtype=np.int64),
    )


def _validate_raw_arrays(
    images: np.ndarray,
    labels: np.ndarray,
    expected_count: int,
    split_name: str,
) -> None:
    if images.dtype != np.uint8:
        raise ValueError(f"Dữ liệu ảnh tập {split_name} không đúng định dạng")
    if images.shape != (expected_count, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Kích thước ảnh tập {split_name} không hợp lệ")
    if labels.shape != (expected_count,):
        raise ValueError(f"Số lượng nhãn tập {split_name} không khớp")
    if set(np.unique(labels).tolist()) != set(range(NUM_CLASSES)):
        raise ValueError(f"Nhãn tập {split_name} thiếu hoặc vượt ngoài 0 đến 9")


def _compute_indices_sha256(train_idx: np.ndarray, val_idx: np.ndarray) -> str:
    hasher = hashlib.sha256()
    hasher.update(np.asarray(train_idx, dtype=np.int64).tobytes())
    hasher.update(np.asarray(val_idx, dtype=np.int64).tobytes())
    return hasher.hexdigest()


def _split_summary(
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    return {
        "seed": seed,
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "test_size": TEST_SIZE,
        "sha256": _compute_indices_sha256(train_idx, val_idx),
        "train_class_counts": {str(c): int(np.sum(labels[train_idx] == c)) for c in range(NUM_CLASSES)},
        "val_class_counts": {str(c): int(np.sum(labels[val_idx] == c)) for c in range(NUM_CLASSES)},
    }


def _read_indices(path: Path, expected_count: int, total: int) -> np.ndarray:
    try:
        indices = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError) as error:
        raise ValueError(f"Không đọc được tệp {path.name}") from error

    if not isinstance(indices, np.ndarray) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(f"Chỉ số trong {path.name} phải là số nguyên")
    if indices.shape != (expected_count,):
        raise ValueError(f"Kích thước danh sách {path.name} không đúng")
    if np.any(indices < 0) or np.any(indices >= total):
        raise ValueError(f"Chỉ số trong {path.name} vượt phạm vi")
    return indices.astype(np.int64, copy=False)


def _verify_split_summary(path: Path, expected: dict[str, Any]) -> None:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError("Không đọc được thông tin chia tập") from error

    if not isinstance(saved, dict):
        raise ValueError("Thông tin chia tập không hợp lệ")
    if saved.get("seed") != expected["seed"]:
        raise ValueError("Cấu hình chia tập đã thay đổi")
    if saved.get("sha256") != expected["sha256"]:
        raise ValueError("Chỉ số chia tập đã thay đổi")
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError("Thống kê bộ chia không khớp dữ liệu")


def create_or_load_splits(
    labels: np.ndarray,
    seed: int = SEED,
    val_size: int = VALIDATION_SIZE,
    splits_dir: Path = SPLITS_DIR,
    force: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_idx_path = splits_dir / "train_indices.npy"
    val_idx_path = splits_dir / "val_indices.npy"
    summary_path = splits_dir / "split_summary.json"

    paths = (train_idx_path, val_idx_path, summary_path)
    if not force and any(path.exists() for path in paths):
        for path in paths:
            if not path.is_file():
                raise ValueError(f"Bộ chia đang thiếu tệp {path.name}")
        total = len(labels)
        train_idx = _read_indices(train_idx_path, total - val_size, total)
        val_idx = _read_indices(val_idx_path, val_size, total)
        if np.unique(np.concatenate((train_idx, val_idx))).size != total:
            raise ValueError("Bộ chia chứa chỉ số trùng lặp")
        _verify_split_summary(summary_path, _split_summary(labels, train_idx, val_idx, seed))
        return train_idx, val_idx

    from sklearn.model_selection import StratifiedShuffleSplit

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(labels)), labels))
    train_idx = np.sort(train_idx.astype(np.int64))
    val_idx = np.sort(val_idx.astype(np.int64))

    np.save(train_idx_path, train_idx)
    np.save(val_idx_path, val_idx)
    summary = _split_summary(labels, train_idx, val_idx, seed)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return train_idx, val_idx


def load_dataset(
    seed: int = SEED,
    raw_dir: Path = RAW_DATA_DIR,
    splits_dir: Path = SPLITS_DIR,
) -> dict[str, DatasetSplit]:
    x_train_full, y_train_full, x_test, y_test = load_raw_mnist(raw_dir=raw_dir)
    _validate_raw_arrays(x_train_full, y_train_full, TRAIN_SIZE + VALIDATION_SIZE, "train_full")
    _validate_raw_arrays(x_test, y_test, TEST_SIZE, "test")

    train_idx, val_idx = create_or_load_splits(
        labels=y_train_full,
        seed=seed,
        val_size=VALIDATION_SIZE,
        splits_dir=splits_dir,
    )

    train_ids = [f"mnist_train_{int(i):05d}" for i in train_idx]
    val_ids = [f"mnist_train_{int(i):05d}" for i in val_idx]
    test_ids = [f"mnist_test_{i:05d}" for i in range(len(x_test))]

    return {
        "train": (x_train_full[train_idx], y_train_full[train_idx], train_ids),
        "val": (x_train_full[val_idx], y_train_full[val_idx], val_ids),
        "test": (x_test, y_test, test_ids),
    }


def get_class_distribution(dataset: dict[str, DatasetSplit]) -> dict[str, dict[int, int]]:
    return {
        split_name: {digit: int(np.sum(labels == digit)) for digit in range(NUM_CLASSES)}
        for split_name, (_, labels, _) in dataset.items()
    }


def export_sample_images(
    dataset: dict[str, DatasetSplit],
    output_dir: Path = SPLITS_DIR / "samples",
    split_name: str = "train",
) -> list[dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    images, labels, sample_ids = dataset[split_name]

    records: list[dict[str, Any]] = []
    for digit in range(NUM_CLASSES):
        indices = np.where(labels == digit)[0]
        if len(indices) == 0:
            raise ValueError(f"Không có ảnh mẫu cho chữ số {digit}")
        idx = int(indices[0])
        sample_id = sample_ids[idx]
        filename = f"digit_{digit}_{sample_id}.png"
        cv2.imwrite(str(output_dir / filename), images[idx])
        records.append(
            {
                "sample_id": sample_id,
                "label": digit,
                "split": split_name,
                "filename": filename,
            }
        )

    manifest_path = output_dir / "samples_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "label", "split", "filename"])
        writer.writeheader()
        writer.writerows(records)

    return records


def load_external_dataset(
    manifest_path: Path = EXTERNAL_MANIFEST_PATH,
    base_dir: Path = EXTERNAL_DATA_DIR,
    split_filter: str | None = None,
) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    if not manifest_path.exists():
        raise FileNotFoundError("Không tìm thấy tệp danh sách ảnh ngoài")

    images: list[np.ndarray] = []
    labels: list[int] = []
    sample_ids: list[str] = []

    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not REQUIRED_MANIFEST_COLUMNS.issubset(set(reader.fieldnames)):
            raise ValueError("Tệp danh sách ảnh ngoài thiếu cột bắt buộc")
        for row in reader:
            if split_filter is not None and row["split"].strip() != split_filter:
                continue
            label = int(row["label"])
            if not (0 <= label < NUM_CLASSES):
                raise ValueError(f"Nhãn ảnh {row['sample_id']} không hợp lệ")
            img_path = base_dir / row["relative_path"].strip()
            if not img_path.exists():
                raise FileNotFoundError(f"Không tìm thấy tệp ảnh {row['relative_path']}")
            img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError(f"Không thể đọc tệp ảnh {row['relative_path']}")
            images.append(img)
            labels.append(label)
            sample_ids.append(row["sample_id"].strip())

    return images, np.asarray(labels, dtype=np.int64), sample_ids


def main() -> None:
    dataset = load_dataset(seed=SEED)
    distribution = get_class_distribution(dataset)
    samples = export_sample_images(dataset)

    print("Hoàn tất chuẩn bị dữ liệu MNIST:")
    for split_name in ("train", "val", "test"):
        imgs, _, _ = dataset[split_name]
        print(f"  {split_name:5s}: {len(imgs):6d} ảnh | shape={imgs.shape} | dtype={imgs.dtype}")
        print(f"  Phân bố 0..9: {distribution[split_name]}")
    print(f"Chỉ số chia tập: {SPLITS_DIR}")
    print(f"Ảnh mẫu ({len(samples)} ảnh): {SPLITS_DIR / 'samples'}")


if __name__ == "__main__":
    main()
