import hashlib
import json
from pathlib import Path

import numpy as np

from src.config import NUM_CLASSES, SEED, SPLITS_DIR, TEST_SIZE, VALIDATION_SIZE


def class_counts(labels: np.ndarray) -> dict[int, int]:
    return {digit: int(np.count_nonzero(labels == digit)) for digit in range(NUM_CLASSES)}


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
) -> dict[str, object]:
    return {
        "seed": seed,
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "test_size": TEST_SIZE,
        "sha256": _compute_indices_sha256(train_idx, val_idx),
        "train_class_counts": {str(k): v for k, v in class_counts(labels[train_idx]).items()},
        "val_class_counts": {str(k): v for k, v in class_counts(labels[val_idx]).items()},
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


def _verify_split_summary(path: Path, expected: dict[str, object]) -> None:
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


def _stratified_indices(
    labels: np.ndarray, seed: int, val_size: int
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import StratifiedShuffleSplit

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(labels)), labels))
    return np.sort(train_idx.astype(np.int64)), np.sort(val_idx.astype(np.int64))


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

    train_idx, val_idx = _stratified_indices(labels, seed, val_size)
    summary = _split_summary(labels, train_idx, val_idx, seed)
    np.save(train_idx_path, train_idx)
    np.save(val_idx_path, val_idx)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return train_idx, val_idx
