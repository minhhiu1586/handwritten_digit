# Kiểm thử tự động và nghiệm thu

Xem kế hoạch và danh sách 12 ca kiểm thử trọng yếu tại [ke-hoach-kiem-thu.md](ke-hoach-kiem-thu.md).

## Cách chạy kiểm thử tự động

Chạy từ thư mục gốc dự án. Nếu chưa có CSV, xem [hướng dẫn chuẩn bị MNIST](../data/README.md).

```powershell
python -m pytest -v
```

Hoặc chạy trong Docker:

```powershell
docker compose run --rm app pytest -v
```

## Phân công tệp kiểm thử tự động

| Tệp kiểm thử | Người phụ trách | Phạm vi kiểm tra |
| --- | --- | --- |
| `tests/test_external.py` | Nguyễn Minh Hiếu (SV2) | Kiểm tra người viết, nhãn, đường dẫn, lọc tập, ảnh trùng và bảng thống kê trên ảnh thử. Xem [hướng dẫn kiểm kê ảnh thật](../data/README.md#kiểm-tra-trước-khi-bàn-giao). |
| `tests/test_mnist_csv.py` | Nguyễn Minh Hiếu (SV2) | Cột dữ liệu, thứ tự điểm ảnh, miền giá trị, nguồn Kaggle và bản lưu nhanh. |
| `tests/test_image_input.py` | Nguyễn Minh Hiếu (SV2) | Đối chiếu RGB, BGR, RGBA, BGRA, ảnh xám, độ trong suốt, hướng EXIF và 10 ảnh mẫu. |
| `tests/test_preprocessing.py` | Trần Đặng Thị Kim Cương (SV1) | Shape đầu ra `(N, 28, 28, 1)`, kiểu `float32`, miền `[0, 1]`, không chia 255 hai lần, từ chối ảnh trống, kiểm tra `augment_image` và `evaluate_model`. |
| `tests/test_dataset_baseline.py` | Nguyễn Minh Hiếu (SV2) | Số lượng tập `54.000 / 6.000 / 10.000`, không trùng lặp giữa các tập, mã `sample_id` nhất quán, output `(N, 10)` và tổng xác suất xấp xỉ 1 của `baseline.keras`. |
| `tests/test_improved_predict.py` | Lê Nguyễn Thanh Hiền (SV3) | Kiến trúc `V1/V2/V3`, output `(N, 10)`, hàm `predict_digit` khớp nhãn với `evaluate_model`, xử lý ảnh trống, bộ ảnh biến đổi cố định trong `robustness.py`. |

## Bảng theo dõi tiêu chí nghiệm thu theo thành viên

### 1. Trần Đặng Thị Kim Cương (SV1)

| Mục | Tiêu chí | Kết quả thực tế | Minh chứng |
| --- | --- | --- | --- |
| 1.1 | Có ảnh minh họa đủ 10 lớp, sơ đồ ghi rõ bước nào chỉ áp dụng cho ảnh ngoài. | Chưa kiểm tra | Chưa có |
| 1.2 | Kiểm tra ảnh trắng, ảnh lệch và ảnh giấy. Đầu ra đúng dạng, không chia 255 hai lần. Lưu hình trước và sau từng bước. | Chưa kiểm tra | Chưa có |
| 2.2 | Mỗi ảnh có mã và nhãn thật. Số dòng dự đoán bằng số mẫu của mỗi điều kiện. Tính lại accuracy từ dự đoán cho cùng kết quả. | Chưa kiểm tra | Chưa có |
| 3.2 | Mỗi nhận xét dẫn đến mã lần chạy hoặc hình minh họa. Phân biệt thử nghiệm thăm dò và đánh giá cuối. | Chưa kiểm tra | Chưa có |
| 3.5 | Mọi hình và bảng được nhắc trong bài. Các số liệu khớp tệp gốc, trích dẫn khớp danh mục. | Chưa kiểm tra | Chưa có |

### 2. Nguyễn Minh Hiếu (SV2)

| Mục | Tiêu chí | Kết quả thực tế | Minh chứng |
| --- | --- | --- | --- |
| 2.1 | Giao 10 ảnh mẫu có nhãn, mỗi lớp một ảnh. Hai bạn tải lại đúng mã mẫu, không giao nhau giữa các tập. | Khớp 70.000 mẫu với CSV và 10/10 ảnh trên máy Hiếu, kể cả khi tải mới trong Docker. Chờ hai máy còn lại và ảnh thật. | [Xác nhận TC-01](../docs/ban-giao.md#xác-nhận-mnist), [kiểm thử](test_dataset_baseline.py) |
| 1.3 | Tải lại mô hình, dự đoán cùng nhãn trên 10 ảnh mẫu như trước khi lưu. Bàn giao lịch sử huấn luyện và cấu hình. | Chưa kiểm tra | Chưa có |
| 2.3 | Hàng là nhãn thật, cột là dự đoán. Tổng ô khớp số ảnh. Dẫn ví dụ cho cặp hay nhầm và ghi rõ đâu là nguyên nhân giả định. | Chưa kiểm tra | Chưa có |
| 3.3 | Có chú thích, tên trục, đơn vị, mã thí nghiệm và nguồn cho từng hình. Số liệu khớp bảng của Cương. | Chưa kiểm tra | Chưa có |
| 3.4 | Mọi trích dẫn tra được đúng tài liệu. Ghi rõ hình tự tạo và hình tham khảo. | Chưa kiểm tra | Chưa có |

### 3. Lê Nguyễn Thanh Hiền (SV3)

| Mục | Tiêu chí | Kết quả thực tế | Minh chứng |
| --- | --- | --- | --- |
| 1.4 | Có bảng thay đổi từng phiên bản, cấu hình và đường học. Chọn theo validation trước khi mở test, kể cả khi cải tiến không tăng điểm. | Chưa kiểm tra | Chưa có |
| 1.5 | Ảnh trống có thông báo. Cùng ảnh, cùng mô hình cho cùng nhãn với chương trình đánh giá. Kiểm tra lại trên máy khác ở tuần 4. | Chưa kiểm tra | Chưa có |
| 2.4 | Chênh lệch accuracy tính bằng điểm phần trăm. Ghi thiết bị và số mẫu, nêu cụ thể trường hợp cải thiện hoặc giảm. | Chưa kiểm tra | Chưa có |
| 2.5 | Hai mô hình nhận cùng ảnh biến đổi. Báo cáo mức giảm so với ảnh sạch, giới hạn của ảnh do ba người viết và thay đổi cần cho 26 lớp. | Chưa kiểm tra | Chưa có |
| 3.1 | Mỗi tiêu chí gắn với mục báo cáo và minh chứng cụ thể. Cả nhóm chạy thử demo, đối chiếu bản cuối vào T4 N7. | Chưa kiểm tra | Chưa có |
