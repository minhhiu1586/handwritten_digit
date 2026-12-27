# Đối chiếu 15 tiêu chí chấm điểm và 5 yêu cầu bắt buộc

## 1. Bảng đối chiếu 15 tiêu chí (Phiếu điểm 330 điểm)

| Mã | Nội dung | Điểm | Chủ trì | Chương / trang | Đường dẫn minh chứng | Người kiểm tra |
| --- | --- | :---: | --- | --- | --- | --- |
| 1.1 | Khảo sát ảnh và thiết kế quy trình | 20 | Kim Cương |  |  |  |
| 1.2 | Tiền xử lý và tăng cường ảnh | 20 | Kim Cương |  |  |  |
| 2.2 | Đánh giá bằng cùng một chương trình | 25 | Kim Cương |  |  |  |
| 3.2 | Ghi lại quá trình lựa chọn giải pháp | 20 | Kim Cương |  |  |  |
| 3.5 | Rà soát hình thức và tính học thuật | 20 | Kim Cương |  |  |  |
| 2.1 | Bàn giao dữ liệu trước tiên | 20 | Minh Hiếu | Chương 3 | [Bộ chia](../data/splits/split_summary.json), [10 ảnh mẫu](../data/splits/samples/samples_manifest.csv), [quy trình ảnh ngoài](../data/README.md) | Chờ Cương và Hiền |
| 1.3 | Xây dựng và giải thích CNN cơ bản | 30 | Minh Hiếu |  |  |  |
| 2.3 | Phân tích lỗi và ma trận nhầm lẫn | 20 | Minh Hiếu |  |  |  |
| 3.3 | Chuẩn hóa hình, sơ đồ và bảng biểu | 25 | Minh Hiếu |  |  |  |
| 3.4 | Tập hợp và đối chiếu nguồn | 20 | Minh Hiếu |  |  |  |
| 1.4 | Triển khai và chọn phương án cải tiến | 20 | Thanh Hiền |  |  |  |
| 1.5 | Tích hợp demo nhận dạng một chữ số | 20 | Thanh Hiền |  |  |  |
| 2.4 | So sánh trực tiếp với CNN cơ bản | 20 | Thanh Hiền |  |  |  |
| 2.5 | Đo độ bền vững và đánh giá khả năng mở rộng | 25 | Thanh Hiền |  |  |  |
| 3.1 | Tổng hợp nội dung báo cáo | 25 | Thanh Hiền |  |  |  |

## 2. Kiểm tra 5 yêu cầu bắt buộc môn Xử lý ảnh số

| STT | Yêu cầu bắt buộc | Chi tiết cần kiểm tra | Trạng thái |
| :---: | --- | --- | --- |
| 1 | Dataset hình ảnh thực tế | Nêu rõ nguồn (MNIST và quy trình tự thu thập ảnh thực tế), kích thước `28 x 28`, định dạng `.png` hoặc `.jpg`, 10 lớp, tỉ lệ `54k/6k/10k` và có minh chứng hình ảnh | Chưa kiểm tra |
| 2 | Mô hình và pipeline hoàn chỉnh | Nêu lý do chọn CNN, đầu vào và đầu ra, sơ đồ pipeline; có biểu đồ Loss/Accuracy và ghi đủ `epoch`, `batch_size`, `optimizer`, `learning_rate` | Chưa kiểm tra |
| 3 | Báo cáo chuẩn khoa học | Đủ 8 chương bắt buộc, tối thiểu 40 trang (không tính phụ lục), có hình minh họa xử lý, có pseudo-code hoặc mô tả thuật toán, trích dẫn chuẩn IEEE | Chưa kiểm tra |
| 4 | Demo ứng dụng chạy được | Streamlit hỗ trợ chọn ảnh từ máy, chụp camera (`st.camera_input`) hoặc vẽ trực tiếp; chạy toàn bộ pipeline; hiển thị ảnh gốc, ảnh trung gian và kết quả dự đoán (nhãn, xác suất) | Chưa kiểm tra |
| 5 | Đánh giá kết quả khoa học | Đủ Accuracy, Precision, Recall, F1-score; bảng so sánh giữa các mô hình và giữa các kỹ thuật tiền xử lý; minh họa đúng sai; phân tích nguyên nhân, hạn chế dataset và hướng cải thiện | Chưa kiểm tra |
