"""Trần Đặng Thị Kim Cương (SV1) | Mục 1.2 | Khung triển khai.

Tăng cường dữ liệu (Data Augmentation) cho tập huấn luyện: xoay nhẹ, dịch chuyển,
thay đổi tỷ lệ nhằm cải thiện khả năng tổng quát hóa của CNN.
"""

from typing import Any


def augment_image(image: Any, seed: int | None = None) -> Any:
    """Tạo biến thể nhẹ của một ảnh train (float32 shape ``(28, 28, 1)`` trong ``[0, 1]``).

    Chỉ sử dụng trong quá trình huấn luyện (không áp dụng cho tập validation/test).
    """
    raise NotImplementedError("SV1 (Kim Cương) sẽ triển khai hàm augment_image().")
