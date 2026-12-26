# 3.1 Tổng hợp nội dung báo cáo

Gửi đề cương T1 N3. Nhận bản thảo từng người, ghép các phần từ phân tích đến demo, kết luận và hạn chế. Lập bảng đối chiếu 15 tiêu chí và 5 yêu cầu bắt buộc của môn Xử lý ảnh số.

## Cấu trúc 8 chương bắt buộc của báo cáo

1. Giới thiệu đề tài (bối cảnh, mục tiêu nhận dạng chữ số từ 0 đến 9 và hướng mở rộng EMNIST Letters)
2. Tổng quan lý thuyết xử lý ảnh (lọc nhiễu Gaussian, phân ngưỡng Otsu/Adaptive, căn giữa, chuẩn hóa, kiến trúc CNN, Dropout, Batch Normalization)
3. Mô tả bài toán và dataset (nguồn MNIST và quy trình tự thu thập ảnh thực tế, kích thước `28 x 28`, định dạng `.png`/`.jpg`, 10 lớp, tỉ lệ `54.000 / 6.000 / 10.000`, minh chứng hình ảnh bắt buộc)
4. Phương pháp đề xuất và mô hình (sơ đồ pipeline 2 nhánh, lý do chọn CNN, đầu vào và đầu ra, pseudo-code hoặc mô tả thuật toán, cấu hình huấn luyện: `epoch`, `batch_size`, `optimizer`, `learning_rate`)
5. Thí nghiệm, kết quả và so sánh (biểu đồ Loss/Accuracy, bảng so sánh giữa các mô hình V0 đến V3 và giữa các kỹ thuật tiền xử lý, Confusion Matrix, phân tích lỗi và độ bền vững)
6. Demo ứng dụng (Streamlit hỗ trợ nạp ảnh, chụp camera, vẽ trực tiếp, hiển thị ảnh gốc, ảnh trung gian và xác suất 10 lớp)
7. Kết luận và hướng phát triển (kết quả đạt được, hạn chế của dataset tự thu thập, yêu cầu mở rộng sang EMNIST Letters 26 lớp)
8. Tài liệu tham khảo đúng chuẩn IEEE

## Tiêu chí bắt buộc cần bảo đảm

- Báo cáo đạt tối thiểu 40 trang (không tính phụ lục).
- Có đầy đủ hình minh họa quá trình xử lý (ảnh gốc, ảnh trung gian, ảnh dự đoán).
- Có pseudo-code hoặc mô tả thuật toán cho pipeline tiền xử lý và huấn luyện CNN.
- Mọi tiêu chí trong [docs/doi-chieu-yeu-cau.md](../../../docs/doi-chieu-yeu-cau.md) gắn với mục báo cáo và minh chứng cụ thể.

## Nội dung nhóm thực hiện

| Ngày | Mã lần chạy hoặc nguồn | Quan sát | Quyết định |
|---|---|---|---|
| | | | |
