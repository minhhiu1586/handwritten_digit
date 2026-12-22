"""Trần Đặng Thị Kim Cương (SV1) | Mục 1.2 | Khung triển khai.

Tiền xử lý ảnh MNIST và ảnh viết tay thực tế (chuyển ảnh xám, lọc Gaussian,
phân ngưỡng Otsu/Adaptive, đảo màu nền-nét, cắt vùng chữ số giữ tỷ lệ + thêm viền,
căn giữa, đưa về 28x28, chuẩn hóa float32 trong [0, 1] đúng một lần).
"""

from typing import Any


def preprocess_mnist(images: Any) -> Any:
    """Chuẩn hóa mảng ảnh MNIST từ uint8 ``(N, 28, 28)`` sang float32 ``(N, 28, 28, 1)`` trong ``[0, 1]``."""
    raise NotImplementedError("SV1 (Kim Cương) sẽ triển khai hàm preprocess_mnist().")


def preprocess_external_image(image: Any, return_steps: bool = False) -> Any:
    """Tiền xử lý một ảnh chữ số viết tay thực tế (ảnh xám hoặc RGB uint8).

    Đầu ra chuẩn: mảng float32 shape ``(1, 28, 28, 1)``, nền tối, nét sáng, giá trị trong ``[0, 1]``.
    Phải phát sinh ``ValueError`` rõ ràng nếu ảnh trống / không phát hiện được chữ số.
    Nếu ``return_steps=True``, trả thêm từ điển các ảnh trung gian để hiển thị trên demo và báo cáo.
    """
    raise NotImplementedError("SV1 (Kim Cương) sẽ triển khai hàm preprocess_external_image().")
