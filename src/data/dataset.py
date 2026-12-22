"""Nguyễn Minh Hiếu (SV2) | Mục 2.1 | Khung triển khai.

Tải tập MNIST, kiểm tra dữ liệu & nhãn, chia phân tầng cố định (54.000 train /
6.000 val / 10.000 test với SEED=42), lưu chỉ số vào data/splits/ và quản lý
dữ liệu ảnh viết tay thực tế theo data/external/manifest.csv.
"""

from typing import Any


def load_dataset(seed: int = 42) -> dict[str, tuple[Any, Any, list[str]]]:
    """Tải dữ liệu MNIST đã chia cố định.

    Returns:
        Từ điển gồm 3 khóa: ``"train"``, ``"val"``, ``"test"``.
        Mỗi giá trị là tuple ``(images, labels, sample_ids)`` trong đó:
        - ``images``: mảng uint8 shape ``(N, 28, 28)``
        - ``labels``: mảng int shape ``(N,)`` thuộc ``0..9``
        - ``sample_ids``: danh sách mã ảnh duy nhất chứa nguồn và chỉ số gốc.
    """
    raise NotImplementedError("SV2 (Minh Hiếu) sẽ triển khai hàm load_dataset().")


def load_external_dataset() -> tuple[Any, Any, list[str]]:
    """Đọc tập ảnh viết tay thực tế dựa trên ``data/external/manifest.csv``."""
    raise NotImplementedError("SV2 (Minh Hiếu) sẽ triển khai hàm load_external_dataset().")
