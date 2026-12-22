"""Lê Nguyễn Thanh Hiền (SV3) | Mục 2.5 | Khung triển khai.

Đánh giá độ bền vững của hai mô hình trên cùng bộ ảnh biến đổi cố định
(xoay, nhiễu, mờ, lệch vị trí), ảnh viết tay thực tế và phân tích khả năng
mở rộng sang EMNIST Letters (26 lớp).
"""

from typing import Any


def generate_perturbed_samples(images: Any, seed: int = 42) -> dict[str, Any]:
    """Tạo bộ ảnh biến đổi cố định (xoay, nhiễu, mờ, dịch) dùng chung cho cả hai mô hình."""
    raise NotImplementedError("SV3 (Thanh Hiền) sẽ triển khai hàm generate_perturbed_samples().")
