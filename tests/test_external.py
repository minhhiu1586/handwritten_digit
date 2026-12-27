import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import EXTERNAL_WRITERS
from src.data import external
from src.data.dataset import load_external_dataset

WRITER, SECOND, THIRD = EXTERNAL_WRITERS
DEV = ["hieu_7_001", WRITER, "7", f"{WRITER}/7_001.png", "dev"]
EVAL = ["cuong_0_001", SECOND, "0", f"{SECOND}/0_001.png", "eval"]


def _manifest(root: Path, *rows: list[str]) -> Path:
    path = root / "manifest.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "writer_id", "label", "relative_path", "split"])
        writer.writerows(rows)
    return path


@pytest.fixture
def photos(tmp_path: Path) -> Path:
    for writer in EXTERNAL_WRITERS:
        (tmp_path / writer).mkdir()
    first = Image.new("L", (20, 12), 255)
    first.putpixel((4, 7), 0)
    first.save(tmp_path / DEV[3])
    second = Image.new("RGB", (16, 24), "white")
    second.putpixel((1, 2), (255, 0, 0))
    second.save(tmp_path / EVAL[3])
    return tmp_path


def test_load_preserves_order_and_filters(photos: Path) -> None:
    manifest = _manifest(photos, EVAL, DEV)
    images, labels, ids = load_external_dataset(manifest, photos)
    assert ids == [EVAL[0], DEV[0]]
    assert labels.dtype == np.int64 and labels.tolist() == [0, 7]
    assert images[0][2, 1].tolist() == [255, 0, 0]
    assert images[1].shape == (12, 20) and images[1].dtype == np.uint8
    for row in (DEV, EVAL):
        selected, labels, ids = load_external_dataset(manifest, photos, row[4])
        assert len(selected) == 1 and ids == [row[0]] and labels.tolist() == [int(row[2])]


def test_no_fixed_quota_or_automatic_split(photos: Path) -> None:
    manifest = _manifest(photos)
    images, labels, ids = load_external_dataset(manifest, photos)
    assert not images and labels.size == 0 and not ids
    with pytest.raises(ValueError, match="dev"):
        load_external_dataset(manifest, photos, "test")


def test_transparent_png_uses_white_paper(photos: Path) -> None:
    image = Image.new("RGBA", (12, 14), (0, 0, 0, 0))
    image.putpixel((3, 4), (0, 0, 0, 255))
    image.save(photos / DEV[3])
    images, _, _ = load_external_dataset(_manifest(photos, DEV), photos)
    assert images[0][0, 0].tolist() == [255, 255, 255]
    assert images[0][4, 3].tolist() == [0, 0, 0]


def test_jpeg_accepts_unicode_names(photos: Path) -> None:
    relative = f"{THIRD}/Chữ số 7.jpg"
    with Image.open(photos / DEV[3]) as image:
        image.save(photos / relative)
    row = ["hien_7_002", THIRD, "7", relative, "dev"]
    images, labels, ids = load_external_dataset(_manifest(photos, row), photos)
    assert len(images) == 1 and labels.tolist() == [7] and ids == [row[0]]


@pytest.mark.parametrize(
    "column,value",
    [
        (0, "  "), (0, "mnist_train_00042"), (1, "unknown"), (1, SECOND),
        (2, "-1"), (2, "10"), (2, "2.5"), (2, "A"), (2, "6"),
        (3, f"{WRITER}/../7_001.png"), (3, f"{WRITER}/7_001.gif"),
        (3, "/outside.png"), (3, r"C:\outside.png"), (3, f"{WRITER}/..\\outside.png"),
        (4, "train"), (4, ""),
    ],
)
def test_rejects_invalid_row_even_when_filtered(photos: Path, column: int, value: str) -> None:
    row = DEV.copy()
    row[column] = value
    with pytest.raises(ValueError, match="Dòng 3"):
        load_external_dataset(_manifest(photos, EVAL, row), photos, "eval")


@pytest.mark.parametrize("row", [DEV[:-1], DEV + ["extra"]])
def test_rejects_incorrect_row_length(photos: Path, row: list[str]) -> None:
    with pytest.raises(ValueError, match="năm cột"):
        load_external_dataset(_manifest(photos, row), photos)


def test_rejects_invalid_header(photos: Path) -> None:
    path = _manifest(photos)
    path.write_text("label,writer_id,split\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Tiêu đề"):
        load_external_dataset(path, photos)


@pytest.mark.parametrize("split", ["dev", "eval", None])
def test_rejects_copy_between_splits(photos: Path, split: str | None) -> None:
    copy = ["hien_7_001", THIRD, "7", f"{THIRD}/7_001.png", "eval"]
    with Image.open(photos / DEV[3]) as original:
        original.convert("RGB").save(photos / copy[3], compress_level=0)
    with pytest.raises(ValueError, match="Dòng 3.*trùng.*2"):
        load_external_dataset(_manifest(photos, DEV, copy), photos, split)


def test_rejects_duplicate_id_or_path(photos: Path) -> None:
    with pytest.raises(ValueError, match="Mã ảnh"):
        load_external_dataset(_manifest(photos, DEV, [DEV[0].upper(), *EVAL[1:]]), photos)
    with pytest.raises(ValueError, match="Đường dẫn"):
        load_external_dataset(_manifest(photos, DEV, ["other", *DEV[1:]]), photos)


def test_rejects_missing_unreadable_and_blank_images(photos: Path) -> None:
    manifest = _manifest(photos, DEV)
    path = photos / DEV[3]
    path.unlink()
    with pytest.raises(FileNotFoundError, match="7_001.png"):
        load_external_dataset(manifest, photos)
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Không đọc"):
        load_external_dataset(manifest, photos)
    Image.new("L", (12, 16), 255).save(path)
    with pytest.raises(ValueError, match="nét chữ"):
        load_external_dataset(manifest, photos)


def test_rejects_link_outside_writer_folder(photos: Path) -> None:
    link = photos / WRITER / "7_002.png"
    link.symlink_to(photos / EVAL[3])
    with pytest.raises(ValueError, match="an toàn"):
        load_external_dataset(_manifest(photos, [*DEV[:3], f"{WRITER}/{link.name}", "dev"]), photos)


def test_report_shows_counts_and_unregistered_files(
    photos: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _manifest(photos, DEV)
    monkeypatch.setattr(external, "EXTERNAL_DATA_DIR", photos)
    monkeypatch.setattr(external, "EXTERNAL_MANIFEST_PATH", manifest)
    external.main()
    report = capsys.readouterr().out
    assert f"{WRITER} | dev | [0, 0, 0, 0, 0, 0, 0, 1, 0, 0] | 1" in report
    assert "0_001.png" in report and "7_001.png" not in report
