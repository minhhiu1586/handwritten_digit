import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import (
    IMAGE_SIZE,
    INPUT_SHAPE,
    NUM_CLASSES,
    PIXEL_DTYPE,
    RAW_DATA_DIR,
    SEED,
    SPLITS_DIR,
    TEST_SIZE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
)
from src.data.dataset import (
    DatasetSplit,
    create_or_load_splits,
    export_sample_images,
    get_class_distribution,
    load_dataset,
    load_external_dataset,
    load_raw_mnist,
)
from src.data.mnist_csv import read_kaggle_mnist
from src.models.baseline_model import build_baseline_model


def test_mnist_split_config_constants() -> None:
    assert SEED == 42
    assert TRAIN_SIZE == 54000
    assert VALIDATION_SIZE == 6000
    assert TEST_SIZE == 10000
    assert IMAGE_SIZE == 28
    assert NUM_CLASSES == 10


@pytest.fixture
def split_labels(tmp_path: Path) -> np.ndarray:
    labels = np.repeat(np.arange(NUM_CLASSES), 10)
    create_or_load_splits(labels, val_size=20, splits_dir=tmp_path)
    return labels


def _split_files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def test_split_reloads_and_rebuilds_identically(tmp_path: Path, split_labels: np.ndarray) -> None:
    saved = _split_files(tmp_path)
    train, val = create_or_load_splits(split_labels, val_size=20, splits_dir=tmp_path)
    np.testing.assert_array_equal(np.sort(np.concatenate([train, val])), np.arange(100))
    np.testing.assert_array_equal(np.bincount(split_labels[val]), np.full(NUM_CLASSES, 2))
    assert _split_files(tmp_path) == saved
    (tmp_path / "train_indices.npy").write_bytes(b"broken")
    create_or_load_splits(split_labels, val_size=20, splits_dir=tmp_path, force=True)
    assert _split_files(tmp_path) == saved


@pytest.mark.parametrize("seed,val_size", [(SEED + 1, 20), (SEED, 10)])
def test_split_rejects_changed_settings(
    tmp_path: Path, split_labels: np.ndarray, seed: int, val_size: int
) -> None:
    saved = _split_files(tmp_path)
    with pytest.raises(ValueError):
        create_or_load_splits(split_labels, seed=seed, val_size=val_size, splits_dir=tmp_path)
    assert _split_files(tmp_path) == saved


@pytest.mark.parametrize("filename", ["train_indices.npy", "val_indices.npy", "split_summary.json"])
def test_split_rejects_incomplete_set(
    tmp_path: Path, split_labels: np.ndarray, filename: str
) -> None:
    (tmp_path / filename).unlink()
    saved = _split_files(tmp_path)
    with pytest.raises(ValueError, match="thiếu"):
        create_or_load_splits(split_labels, val_size=20, splits_dir=tmp_path)
    assert _split_files(tmp_path) == saved


@pytest.mark.parametrize(
    "defect",
    ["duplicate", "overlap", "negative", "overflow", "float", "matrix", "short", "reordered"],
)
def test_split_rejects_invalid_indices(
    tmp_path: Path, split_labels: np.ndarray, defect: str
) -> None:
    path = tmp_path / "train_indices.npy"
    train = np.load(path)
    invalid = {
        "duplicate": np.r_[train[1], train[1:]],
        "overlap": np.r_[np.load(tmp_path / "val_indices.npy")[0], train[1:]],
        "negative": np.r_[-1, train[1:]],
        "overflow": np.r_[len(split_labels), train[1:]],
        "float": train.astype(float),
        "matrix": train.reshape(-1, 1),
        "short": train[:-1],
        "reordered": train[::-1],
    }
    np.save(path, invalid[defect])
    saved = _split_files(tmp_path)
    with pytest.raises(ValueError):
        create_or_load_splits(split_labels, val_size=20, splits_dir=tmp_path)
    assert _split_files(tmp_path) == saved


@pytest.mark.parametrize("filename", ["val_indices.npy", "split_summary.json"])
def test_split_rejects_unreadable_file(
    tmp_path: Path, split_labels: np.ndarray, filename: str
) -> None:
    (tmp_path / filename).write_bytes(b"broken")
    saved = _split_files(tmp_path)
    with pytest.raises(ValueError, match="đọc"):
        create_or_load_splits(split_labels, val_size=20, splits_dir=tmp_path)
    assert _split_files(tmp_path) == saved


@pytest.mark.parametrize("field", ["sha256", "train_size", "test_size", "val_class_counts"])
def test_split_rejects_wrong_summary(
    tmp_path: Path, split_labels: np.ndarray, field: str
) -> None:
    path = tmp_path / "split_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary[field] = None
    path.write_text(json.dumps(summary), encoding="utf-8")
    saved = _split_files(tmp_path)
    with pytest.raises(ValueError):
        create_or_load_splits(split_labels, val_size=20, splits_dir=tmp_path)
    assert _split_files(tmp_path) == saved


@pytest.fixture(scope="module")
def mnist_dataset() -> dict[str, DatasetSplit]:
    for filename in ("train_indices.npy", "val_indices.npy", "split_summary.json"):
        assert (SPLITS_DIR / filename).is_file(), f"Thiếu tệp chia tập {filename}"
    return load_dataset(seed=SEED)


def test_mnist_split_matches_saved_indices(tmp_path: Path) -> None:
    _, labels, _, _ = load_raw_mnist()
    train, val = create_or_load_splits(labels, splits_dir=tmp_path)
    np.testing.assert_array_equal(train, np.load(SPLITS_DIR / "train_indices.npy"))
    np.testing.assert_array_equal(val, np.load(SPLITS_DIR / "val_indices.npy"))
    generated = (tmp_path / "split_summary.json").read_text(encoding="utf-8")
    saved = (SPLITS_DIR / "split_summary.json").read_text(encoding="utf-8")
    summary = json.loads(saved)
    assert json.loads(generated) == summary
    print(f"\nSHA-256 bộ chia: {summary['sha256']}")


def test_mnist_splits_and_disjoint_ids(mnist_dataset: dict[str, DatasetSplit]) -> None:
    data = mnist_dataset
    assert set(data.keys()) == {"train", "val", "test"}

    train_x, train_y, train_ids = data["train"]
    val_x, val_y, val_ids = data["val"]
    test_x, test_y, test_ids = data["test"]

    assert train_x.shape == (TRAIN_SIZE, IMAGE_SIZE, IMAGE_SIZE)
    assert val_x.shape == (VALIDATION_SIZE, IMAGE_SIZE, IMAGE_SIZE)
    assert test_x.shape == (TEST_SIZE, IMAGE_SIZE, IMAGE_SIZE)

    assert train_x.dtype == np.uint8
    assert val_x.dtype == np.uint8
    assert test_x.dtype == np.uint8

    assert set(np.unique(train_y).tolist()) == set(range(NUM_CLASSES))
    assert set(np.unique(val_y).tolist()) == set(range(NUM_CLASSES))
    assert set(np.unique(test_y).tolist()) == set(range(NUM_CLASSES))

    assert len(set(train_ids)) == TRAIN_SIZE
    assert len(set(val_ids)) == VALIDATION_SIZE
    assert len(set(test_ids)) == TEST_SIZE
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)


def _check_mnist_rows(
    split: DatasetSplit,
    source: str,
    indices: np.ndarray,
    images: np.ndarray,
    labels: np.ndarray,
) -> None:
    actual_images, actual_labels, ids = split
    assert ids == [f"mnist_{source}_{index:05d}" for index in indices]
    np.testing.assert_array_equal(actual_labels, labels[indices], strict=True)
    np.testing.assert_array_equal(actual_images, images[indices], strict=True)


def test_mnist_matches_csv_rows(mnist_dataset: dict[str, DatasetSplit]) -> None:
    train_x, train_y, test_x, test_y = read_kaggle_mnist(RAW_DATA_DIR / "mnist", None)
    for name in ("train", "val"):
        indices = np.load(SPLITS_DIR / f"{name}_indices.npy", allow_pickle=False)
        _check_mnist_rows(mnist_dataset[name], "train", indices, train_x, train_y)
    _check_mnist_rows(mnist_dataset["test"], "test", np.arange(TEST_SIZE), test_x, test_y)
    print(f"\nKhớp CSV: train {TRAIN_SIZE}, val {VALIDATION_SIZE}, test {TEST_SIZE}")


def test_mnist_class_distribution_and_sample_export(
    tmp_path: Path, mnist_dataset: dict[str, DatasetSplit]
) -> None:
    data = mnist_dataset
    dist = get_class_distribution(data)
    assert sum(dist["train"].values()) == TRAIN_SIZE
    assert sum(dist["val"].values()) == VALIDATION_SIZE
    assert sum(dist["test"].values()) == TEST_SIZE

    records = export_sample_images(data, output_dir=tmp_path)
    assert len(records) == NUM_CLASSES
    assert [r["label"] for r in records] == list(range(NUM_CLASSES))
    assert (tmp_path / "samples_manifest.csv").exists()
    samples = SPLITS_DIR / "samples"
    with (samples / "samples_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    assert manifest == [dict(record, label=str(record["label"])) for record in records]
    assert {path.name for path in samples.glob("*.png")} == {r["filename"] for r in records}
    train_x, train_y, train_ids = data["train"]
    for record in records:
        index = train_ids.index(record["sample_id"])
        assert record["split"] == "train"
        assert train_y[index] == record["label"]
        generated = cv2.imread(str(tmp_path / record["filename"]), cv2.IMREAD_UNCHANGED)
        saved = cv2.imread(str(samples / record["filename"]), cv2.IMREAD_UNCHANGED)
        assert generated is not None and saved is not None
        np.testing.assert_array_equal(saved, train_x[index], strict=True)
        np.testing.assert_array_equal(generated, saved, strict=True)
    print("\nMã mẫu theo nhãn 0 đến 9:", ", ".join(r["sample_id"] for r in records))


def test_failed_export_does_not_publish_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)
    images = np.zeros((1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    data = {"train": (images, np.array([0]), ["mnist_train_00001"])}
    with pytest.raises(OSError, match="Không lưu"):
        export_sample_images(data, output_dir=tmp_path)
    assert not (tmp_path / "samples_manifest.csv").exists()


def test_load_external_dataset_reads_manifest(tmp_path: Path) -> None:
    writer_dir = tmp_path / "NguyenMinhHieu"
    writer_dir.mkdir()
    digit = np.full((32, 32), 255, dtype=np.uint8)
    cv2.putText(digit, "7", (4, 26), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    cv2.imwrite(str(writer_dir / "7_001.png"), digit)

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "sample_id,writer_id,label,relative_path,split\n"
        "hieu_7_001,NguyenMinhHieu,7,NguyenMinhHieu/7_001.png,eval\n",
        encoding="utf-8",
    )

    imgs, labels, ids = load_external_dataset(manifest_path=manifest, base_dir=tmp_path)
    assert len(imgs) == 1
    assert imgs[0].shape == (32, 32)
    assert labels.tolist() == [7]
    assert ids == ["hieu_7_001"]


@pytest.mark.skip(reason="Mở sau khi hoàn thành build_baseline_model")
def test_baseline_model_output_shape() -> None:
    model = build_baseline_model()
    preds = model.predict(np.zeros((2, *INPUT_SHAPE), dtype=PIXEL_DTYPE), verbose=0)
    assert preds.shape == (2, NUM_CLASSES)
    assert np.allclose(preds.sum(axis=1), 1.0, atol=1e-5)
