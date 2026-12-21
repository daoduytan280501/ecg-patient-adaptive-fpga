# P13 — Hiệu chỉnh trên một backbone toàn cục mạnh hơn (R3.6), 17/12/2026

**Mục đích.** Reviewer 3 cho rằng mức tăng nhờ hiệu chỉnh có thể chỉ phản ánh mô hình gốc yếu. P13 kiểm tra xem mức tăng có còn khi backbone mạnh hơn. Đây là phân tích hậu kiểm bằng phần mềm (số thực), và được khóa trước khi chạy.

## Dữ liệu và tiền xử lý
- Giống bài nộp: `pc_pre_int.extract_both` cho ra cửa sổ số thực 360 mẫu @180 Hz và 8 đặc trưng RR, kèm `rr_normalize`.
- Phân chia DS1/DS2 và đoạn hiệu chỉnh 5 phút giữ nguyên. Script tự kiểm: DS1 có 50 957 nhịp, DS2 có 49 649 nhịp, đoạn hiệu chỉnh DS2 có 8 209 nhịp.

## Các ứng viên (PyTorch, cùng công thức huấn luyện)
Mọi ứng viên có embedding 32 chiều sau ReLU và lớp đầu ra 4 lớp (132 tham số), nên các luật hiệu chỉnh dùng được nguyên.

| Mã | Mô tả |
|---|---|
| C0 `f2` | Bản sao F2 trong PyTorch: Conv 16@7, 32@5, 32@5 (ReLU, MaxPool 2) + RR dense 16 → dense 32 → 4. Dùng làm tham chiếu cùng framework. |
| C1 `f2wide` | Conv 32@7, 64@5, 64@5, 64@5 (ReLU, MaxPool 2) + RR dense 32 → dense 64 → dense 32 → 4. |
| C2 `resnet` | Stem Conv 32@15 + BN + ReLU + MaxPool 2; 5 khối residual (32, 64↓2, 64, 128↓2, 128; mỗi khối 2×Conv k7 + BN); global avg + max pool; RR MLP 8→32; dense 64 (dropout 0,2) → dense 32 → 4. |

## Huấn luyện (giống F2)
- Focal loss γ = 2, trọng số class-balanced β = 0,999 với cap 25.
- Adam lr 5×10⁻⁴, batch 512, tối đa 50 epoch, patience 10.
- EMA 0,99; đánh giá bằng trọng số EMA.
- Tăng cường dữ liệu: co giãn thời gian ±10 % theo batch, biên độ 0,85–1,15, nhiễu 0,02, trôi nền ±0,08, dịch −4..+4 mẫu, cắt về ±1,98.

## Chọn mô hình — chỉ trên DS1
1. CV 3 fold theo bản ghi (`make_folds`, bản ghi 208 luôn ở tập train), 5 seed (1–5).
   - Mỗi fold: chọn epoch có macro-F1 validation tốt nhất.
   - Offset theo lớp chọn bằng `tune_bias` (coordinate ascent trên lưới −3..3, bước 0,1) trên logit validation.
2. **Điểm CV** của một ứng viên = trung bình macro-F1 validation tốt nhất (chưa cộng offset) trên 3 fold × 5 seed.
3. **Backbone mạnh hơn** = ứng viên có điểm CV cao hơn giữa C1 và C2. C0 luôn được chạy làm tham chiếu.
4. Nếu cả C1 và C2 đều không vượt C0 về điểm CV, P13 vẫn báo cáo ứng viên cao hơn trong hai, ghi rõ là không mạnh hơn trên DS1.
5. Mô hình cuối mỗi seed: huấn luyện trên toàn bộ DS1 với số epoch = round(TB 3 fold), offset = TB offset của 3 fold.

## Đánh giá trên DS2 — một lần, cấu hình khóa
- Áp dụng cho C0 và backbone được chọn, 5 seed, số thực (quant = False).
- **Các luật**, siêu tham số lấy đúng như bài nộp, không chỉnh lại:
  - `none`;
  - `offset_int` (τ = 20);
  - `GA-R` (β 0,1, c_max 1, ρ 0,5, η 0,05, λ 0,01, T 300);
  - `head_scratch_fair` (η 0,05, T 300, c_max 1, λ 0, absent = fix).
- **Anchor:** 25 nhịp mỗi lớp từ DS1, chọn bằng `sample_anchor_idx(seed = s)`, embedding lấy từ mô hình cuối.
- **Báo cáo:**
  - acc, macro-F1, κ, jκ, Se/+P từng lớp (TB ± SD 5 seed);
  - Δjκ của mỗi luật so với none;
  - số bản ghi cải thiện/giảm, Wilcoxon theo bản ghi so với none;
  - số bản ghi bị hại > 0,05;
  - absent-class Se.

## Diễn giải đặt trước
So sánh Δjκ (luật − none) giữa backbone mạnh hơn và C0 (cùng framework), và với F2 trong bài.
- Δ giảm rõ: lợi ích của hiệu chỉnh phụ thuộc vào độ yếu của mô hình gốc. Bài sẽ viết đúng như vậy.
- Δ vẫn lớn: hiệu chỉnh vẫn có ích với backbone mạnh hơn.
- Nếu none của backbone mạnh hơn không tốt hơn C0 trên DS2, kết quả được báo cáo như vậy, không chọn lại.
