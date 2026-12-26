"""Lê Nguyễn Thanh Hiền (SV3) | Mục 1.5 | Khung triển khai.

Giao diện demo Streamlit:
- Đầu vào: tải ảnh từ máy, chụp ảnh bằng camera (st.camera_input), hoặc vẽ trực tiếp (streamlit-drawable-canvas).
- Hiển thị ảnh gốc và các ảnh trung gian của từng bước tiền xử lý.
- Lựa chọn mô hình CNN cơ bản (V0) hoặc CNN cải tiến (V1–V3).
- Hiển thị kết quả dự đoán và biểu đồ xác suất 10 chữ số (0–9).
- Xử lý và cảnh báo rõ ràng đối với ảnh trống.

Cách chạy từ thư mục gốc:
    streamlit run src/app/streamlit_app.py
"""


def main() -> None:
    """Khởi chạy giao diện Streamlit."""
    import streamlit as st

    st.set_page_config(page_title="Nhận dạng chữ số viết tay", layout="centered")
    st.title("Nhận dạng chữ số viết tay (0–9)")
    st.info("Khung giao diện demo đang chờ tích hợp mô hình từ SV2/SV3 và tiền xử lý từ SV1.")


if __name__ == "__main__":
    main()
