"""Lê Nguyễn Thanh Hiền (SV3) | Mục 1.5 | Khung triển khai.

Hàm dự đoán một chữ số viết tay sử dụng tiền xử lý ảnh ngoài của Kim Cương
(src.data.preprocessing.preprocess_external_image) để đảm bảo kết quả trên demo
khớp hoàn toàn với chương trình đánh giá.
"""

from typing import Any


def predict_digit(image: Any, model: Any) -> dict[str, Any]:
    """Dự đoán chữ số từ ảnh đầu vào và trả về nhãn dự đoán, xác suất 10 lớp cùng ảnh trung gian."""
    raise NotImplementedError("SV3 (Thanh Hiền) sẽ triển khai hàm predict_digit().")
