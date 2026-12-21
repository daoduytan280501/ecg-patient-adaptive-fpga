# Phụ lục 1 của protocol hậu kiểm (17/12/2026)

Viết sau khi đã chạy P1–P9, trước khi chạy P10. Bổ sung một phân tích cho ý R4.3 của Reviewer 4: đặc trưng của backbone cố định có đủ phân biệt hay không. Không chọn lại cấu hình nào của các luật hiệu chỉnh.

## P10. Lớp cuối tham chiếu "oracle" trên backbone cố định (DS2, 5 seed)

**Chia dữ liệu.** Với mỗi bản ghi, đoạn đánh giá (sau phút 5) được chia theo thời gian thành nửa đầu H1 và nửa sau H2.

**Hai lớp cuối tham chiếu**, đều là hồi quy softmax trên embedding số nguyên của seed tương ứng:
- **(a) oracle_split:** huấn luyện trên nhãn thật của đoạn hiệu chỉnh cộng H1, đánh giá trên H2.
- **(b) oracle_insample:** huấn luyện và đánh giá trên toàn bộ đoạn đánh giá. Đây là cận trên của khả năng phân tách tuyến tính, không phải một phương pháp.

**Cách huấn luyện:**
- trọng số lớp cân bằng n/(4 n_c), chỉ cho các lớp có mặt;
- chuẩn hóa embedding theo độ lệch chuẩn;
- phạt L2 bằng 1e-3 trên W;
- tối ưu bằng L-BFGS (scipy, tối đa 500 vòng);
- tính bằng số thực, không lượng tử.

**So sánh.** Trên đúng các nhịp H2: none và GA-R (dự đoán đã có từ lần chạy P1, cấu hình khóa), so với (a). Báo cáo:
- jκ, macro-F1, Se/+P của S gộp trên H2;
- balanced accuracy trung bình theo bản ghi;
- với (b): jκ và balanced accuracy theo bản ghi trên toàn đoạn đánh giá.

**Diễn giải đặt trước:**
- Nếu (a) cao hơn none rõ rệt, phần lớn lỗi của mô hình toàn cục là do biên quyết định không phù hợp với bệnh nhân, không phải do embedding mất thông tin.
- Các bản ghi mà (b) vẫn thấp là nơi embedding không đủ phân biệt.
