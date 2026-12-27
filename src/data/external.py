import csv
import hashlib
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.config import (
    EXTERNAL_DATA_DIR,
    EXTERNAL_MANIFEST_PATH,
    EXTERNAL_SPLITS,
    EXTERNAL_WRITERS,
    NUM_CLASSES,
)

MANIFEST_COLUMNS = ("sample_id", "writer_id", "label", "relative_path", "split")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class ExternalSample:
    sample_id: str
    writer_id: str
    label: int
    path: Path
    split: str


def _image_path(root: Path, writer: str, relative: str, label: str) -> Path:
    parts = relative.split("/")
    if (
        len(parts) != 2
        or parts[0] != writer
        or "\\" in relative
        or ":" in relative
        or "\x00" in relative
        or parts[-1] in {"", ".", ".."}
    ):
        raise ValueError("Đường dẫn phải thuộc thư mục người viết")
    path = root / relative
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError("Chỉ nhận ảnh PNG hoặc JPEG")
    if path.parent.is_symlink() or path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Đường dẫn ảnh không an toàn")
    if re.fullmatch(r"[0-9]_[0-9]+", path.stem) and path.stem[0] != label:
        raise ValueError("Nhãn không khớp tên tệp ảnh")
    return path


def _parse_sample(row: list[str], root: Path) -> ExternalSample:
    if len(row) != len(MANIFEST_COLUMNS) or not all(field.strip() for field in row):
        raise ValueError("Cần điền đủ năm cột dữ liệu")
    sample_id, writer, label, relative, split = (field.strip() for field in row)
    if writer not in EXTERNAL_WRITERS:
        raise ValueError("Mã người viết không hợp lệ")
    if split not in EXTERNAL_SPLITS:
        raise ValueError("Chỉ chọn tập dev hoặc eval")
    if not re.fullmatch(r"[0-9]", label) or int(label) >= NUM_CLASSES:
        raise ValueError("Nhãn phải từ 0 đến 9")
    if sample_id.casefold().startswith("mnist_"):
        raise ValueError("Mã ảnh này dành cho MNIST")
    path = _image_path(root, writer, relative, label)
    return ExternalSample(sample_id, writer, int(label), path, split)


def _read_image(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh {path.name}")
    try:
        with Image.open(path, formats=("PNG", "JPEG")) as source:
            image = ImageOps.exif_transpose(source)
            if image.has_transparency_data:
                rgba = image.convert("RGBA")
                image = Image.new("RGB", rgba.size, "white")
                image.paste(rgba, mask=rgba.getchannel("A"))
            elif image.mode != "L":
                image = image.convert("RGB")
            pixels = np.asarray(image)
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"Không đọc được ảnh {path.name}") from error
    if np.all(pixels == pixels[0, 0]):
        raise ValueError(f"Ảnh {path.name} không có nét chữ")
    return pixels


def _fingerprint(pixels: np.ndarray) -> bytes:
    rgb = np.repeat(pixels[:, :, None], 3, axis=2) if pixels.ndim == 2 else pixels
    digest = hashlib.sha256(str(rgb.shape).encode())
    digest.update(rgb)
    return digest.digest()


def iter_external_samples(
    manifest_path: Path, base_dir: Path
) -> Iterator[tuple[ExternalSample, np.ndarray]]:
    if not manifest_path.is_file():
        raise FileNotFoundError("Không tìm thấy danh sách ảnh ngoài")
    root = base_dir.resolve()
    ids: set[str] = set()
    paths: set[str] = set()
    fingerprints: dict[bytes, int] = {}
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        try:
            if next(reader, None) != list(MANIFEST_COLUMNS):
                raise ValueError("Tiêu đề danh sách ảnh không đúng")
            for row in reader:
                if not row:
                    continue
                sample = _parse_sample(row, root)
                key = sample.sample_id.casefold()
                path = str(sample.path).casefold()
                if key in ids:
                    raise ValueError("Mã ảnh đã được sử dụng")
                if path in paths:
                    raise ValueError("Đường dẫn ảnh đã được sử dụng")
                pixels = _read_image(sample.path)
                fingerprint = _fingerprint(pixels)
                if fingerprint in fingerprints:
                    raise ValueError(f"Ảnh trùng với dòng {fingerprints[fingerprint]}")
                ids.add(key)
                paths.add(path)
                fingerprints[fingerprint] = reader.line_num
                yield sample, pixels
        except (csv.Error, UnicodeError) as error:
            raise ValueError("Kiểm tra định dạng tệp danh sách") from error
        except (ValueError, FileNotFoundError) as error:
            raise type(error)(f"Dòng {reader.line_num}. {error}") from error


def main() -> None:
    counts: Counter[tuple[str, str, int]] = Counter()
    registered: set[Path] = set()
    for sample, _ in iter_external_samples(EXTERNAL_MANIFEST_PATH, EXTERNAL_DATA_DIR):
        counts[sample.writer_id, sample.split, sample.label] += 1
        registered.add(sample.path)
    if not registered:
        print("Chưa có ảnh nào được đăng ký.")
    else:
        print("Người viết | Tập | Số ảnh theo nhãn 0 đến 9 | Tổng")
        for writer in EXTERNAL_WRITERS:
            for split in EXTERNAL_SPLITS:
                values = [counts[writer, split, digit] for digit in range(NUM_CLASSES)]
                print(writer, split, values, sum(values), sep=" | ")
    for path in sorted(EXTERNAL_DATA_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and path not in registered:
            print(f"Ảnh chưa đăng ký: {path.relative_to(EXTERNAL_DATA_DIR)}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from None
