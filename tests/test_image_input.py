from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.config import EXTERNAL_WRITERS, SPLITS_DIR
from src.data.dataset import load_external_dataset
from src.data.image_input import ColorOrder, image_from_array, read_image


@pytest.fixture
def rgb() -> np.ndarray:
    return np.array(
        [[[255, 0, 0], [0, 0, 255], [0, 255, 0]],
         [[255, 255, 255], [0, 0, 0], [24, 48, 96]]],
        dtype=np.uint8,
    )


def test_manifest_upload_opencv_and_canvas_match(tmp_path: Path, rgb: np.ndarray) -> None:
    writer = EXTERNAL_WRITERS[0]
    path = tmp_path / writer / "7_001.png"
    path.parent.mkdir()
    Image.fromarray(rgb).save(path)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "sample_id,writer_id,label,relative_path,split\n"
        f"hieu_7_001,{writer},7,{writer}/7_001.png,dev\n",
        encoding="utf-8",
    )
    photos, _, _ = load_external_dataset(manifest, tmp_path)
    upload = BytesIO(path.read_bytes())
    upload.seek(0, 2)
    bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)
    for actual in (
        photos[0],
        read_image(upload),
        read_image(path.read_bytes()),
        image_from_array(rgb, color_order="RGB"),
        image_from_array(bgr, color_order="BGR"),
        image_from_array(canvas, color_order="RGBA"),
    ):
        np.testing.assert_array_equal(actual, rgb, strict=True)
        assert cv2.cvtColor(actual, cv2.COLOR_RGB2GRAY)[0].tolist() == [76, 29, 150]
    assert not upload.closed


def test_alpha_blends_on_white_before_discarding_channel() -> None:
    rgba = np.array([[[32, 5, 90, 0], [255, 0, 0, 128], [0, 0, 255, 255]]], np.uint8)
    original = rgba.copy()
    stream = BytesIO()
    Image.fromarray(rgba).save(stream, format="PNG")
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    expected = np.array([[[255, 255, 255], [255, 127, 127], [0, 0, 255]]], np.uint8)
    for actual in (
        read_image(stream),
        image_from_array(rgba, color_order="RGBA"),
        image_from_array(bgra, color_order="BGRA"),
    ):
        np.testing.assert_array_equal(actual, expected, strict=True)
    np.testing.assert_array_equal(original, rgba)


def test_camera_jpeg_and_file_follow_exif(tmp_path: Path, rgb: np.ndarray) -> None:
    path = tmp_path / "camera.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(rgb).save(path, exif=exif)
    with Image.open(path) as original:
        expected = np.rot90(np.asarray(original), k=-1)
    np.testing.assert_array_equal(read_image(path), expected, strict=True)
    np.testing.assert_array_equal(read_image(BytesIO(path.read_bytes())), expected, strict=True)


def test_gray_keeps_original_intensities_and_dimensions() -> None:
    gray = np.array([[0, 127, 255], [18, 36, 72]], np.uint8)
    stream = BytesIO()
    Image.fromarray(gray).save(stream, format="PNG")
    for actual in (
        read_image(stream),
        image_from_array(gray, color_order="GRAY"),
        image_from_array(gray[:, :, None], color_order="GRAY"),
    ):
        np.testing.assert_array_equal(actual, gray, strict=True)


def test_ten_saved_digits_match_when_read_as_gray_bgr_or_rgba() -> None:
    paths = sorted((SPLITS_DIR / "samples").glob("digit_*.png"))
    assert len(paths) == 10
    for path in paths:
        payload = path.read_bytes()
        gray = read_image(BytesIO(payload))
        bgr = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        with Image.open(BytesIO(payload)) as original:
            rgba = np.asarray(original.convert("RGBA"))
        expected = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        np.testing.assert_array_equal(image_from_array(bgr, color_order="BGR"), expected, strict=True)
        np.testing.assert_array_equal(image_from_array(rgba, color_order="RGBA"), expected, strict=True)


@pytest.mark.parametrize(
    "image,order",
    [
        (np.zeros((0, 3, 3), np.uint8), "RGB"),
        (np.zeros((2, 3), np.float32), "GRAY"),
        (np.zeros((2, 3), np.int16), "GRAY"),
        (np.zeros((2, 3, 3), np.uint8), "GRAY"),
        (np.zeros((2, 3, 1), np.uint8), "RGB"),
        (np.zeros((2, 3, 3), np.uint8), "RGBA"),
        (np.zeros((2, 3, 4), np.uint8), "BGR"),
        (np.zeros((1, 2, 3, 3), np.uint8), "RGB"),
        (np.zeros((2, 3, 3), np.uint8), "XYZ"),
    ],
)
def test_invalid_input_fails_before_conversion(image: np.ndarray, order: ColorOrder) -> None:
    with pytest.raises(ValueError) as error:
        image_from_array(image, color_order=order)
    assert "nét chữ" not in str(error.value)


def test_transparent_canvas_with_hidden_color_is_blank(rgb: np.ndarray) -> None:
    rgba = cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA)
    rgba[:, :, 3] = 0
    with pytest.raises(ValueError, match="nét chữ"):
        image_from_array(rgba, color_order="RGBA")


@pytest.mark.parametrize("payload", [b"", b"not an image"])
def test_rejects_broken_upload(payload: bytes) -> None:
    with pytest.raises(ValueError, match="Không đọc"):
        read_image(payload)
