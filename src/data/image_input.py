from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Literal

import cv2
import numpy as np
from PIL import Image, ImageOps

ColorOrder = Literal["GRAY", "RGB", "BGR", "RGBA", "BGRA"]


def _visible_pixels(image: Image.Image) -> np.ndarray:
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    elif image.mode not in ("L", "RGB"):
        image = image.convert("RGB")
    pixels = np.array(image)
    if pixels.size == 0 or np.all(pixels == pixels[0, 0]):
        raise ValueError("Ảnh không có nét chữ")
    return pixels


def read_image(source: Path | BinaryIO | bytes) -> np.ndarray:
    if isinstance(source, Path) and not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh {source.name}")
    if isinstance(source, bytes):
        source = BytesIO(source)
    if not isinstance(source, Path) and not hasattr(source, "read"):
        raise ValueError("Hãy chọn một tệp ảnh hợp lệ")
    try:
        with Image.open(source, formats=("PNG", "JPEG")) as image:
            oriented = ImageOps.exif_transpose(image)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise ValueError("Không đọc được ảnh đã chọn") from error
    return _visible_pixels(oriented)


def image_from_array(image: np.ndarray, *, color_order: ColorOrder) -> np.ndarray:
    if not isinstance(image, np.ndarray) or not image.size:
        raise ValueError("Chưa có ảnh để xử lý")
    if image.dtype != np.uint8:
        raise ValueError("Cần ảnh gốc chưa chuẩn hóa")

    if color_order == "GRAY" and image.ndim == 3 and image.shape[2] == 1:
        image = image[:, :, 0]
    expected = {"GRAY": 1, "RGB": 3, "BGR": 3, "RGBA": 4, "BGRA": 4}
    if color_order not in expected:
        raise ValueError("Thứ tự kênh màu không hợp lệ")
    if color_order == "GRAY":
        if image.ndim != 2:
            raise ValueError("Kích thước ảnh xám không hợp lệ")
    elif image.ndim != 3 or image.shape[2] != expected[color_order]:
        raise ValueError("Số kênh màu không khớp với ảnh")

    if color_order == "BGR":
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif color_order == "BGRA":
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    return _visible_pixels(Image.fromarray(image))
