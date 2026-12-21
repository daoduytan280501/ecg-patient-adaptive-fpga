# Phụ lục 2 của protocol hậu kiểm (17/12/2026)

Viết trước khi chạy P11 và P12. Mục đích: trả lời R3.9 (độ nhạy theo cách chọn anchor) và R4.6 (vì sao có bản ghi được lợi, có bản ghi bị hại). Không chọn lại cấu hình nào.

## P11. Độ nhạy của GA-R với lần rút anchor ngẫu nhiên (DS2)

**Cách lấy anchor:**
- DS1 được trích lại bằng pipeline của exp4 (`pc_pre_int.extract_both`). Đã kiểm: với chỉ số rút gốc `sample_anchor_idx(seed = s)`, 100 anchor tính lại trùng **từng bit** với anchor trong `exp4_emb_int_s{s}.npz` ở cả 5 seed.
- Mỗi seed mô hình rút thêm 10 bộ anchor mới (25 nhịp mỗi lớp, từ toàn bộ DS1) với hạt giống `1000·s + d`, d = 1..10.

**Cách chạy:** GA-R với cấu hình khóa, mỗi bộ anchor chạy với nhãn sạch và 9 điều kiện nhiễu × 3 lần rút.

**Báo cáo:**
- phân bố (min, median, max, SD) của 10 bộ rút cho: jκ gộp; absent-class Se; số bản ghi bị hại > 0,05 khi nhãn sạch; số bản ghi bị hại trung bình dưới nhiễu;
- vị trí của bộ anchor gốc trong phân bố đó.

## P12. Phân tích bản ghi được lợi và bị hại (DS2, seed 3, mô tả)

**Các bản ghi:**
- 200: bị GA-R làm hại;
- 222: gần ngưỡng hại; lớp S vắng trong 5 phút đầu;
- 232: được lợi lớn ở lớp S;
- 213: được lợi lớn ở lớp F.

**Nội dung cho mỗi bản ghi:**
- dạng sóng trung bình (± SD) theo lớp, cửa sổ đầu vào int8;
- chiếu PCA 2D của embedding (PCA khớp trên các nhịp đánh giá của bản ghi), tô màu theo nhãn thật;
- ma trận nhầm lẫn của none, GA-R, offset_int và fair trên đoạn đánh giá;
- số nhịp mỗi lớp trong đoạn hiệu chỉnh.

Đây là phân tích mô tả, không kiểm định.
