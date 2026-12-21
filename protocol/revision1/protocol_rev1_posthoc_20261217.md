# Protocol phân tích hậu kiểm cho bản sửa BSPC (vòng 1), 17/12/2026

Mọi phân tích dưới đây là **hậu kiểm** (post hoc), làm sau khi đã thấy kết quả bài nộp và phản biện. Không chọn lại siêu tham số hay cấu hình nào. Tất cả dùng cấu hình đã khóa: `protocol/locked/ds1_selected_rev5b_20261025.json` (offset_int, GA-R) và `protocol/locked/e13_selected.json` (head_scratch_fair, mục S_rob). File này được khóa SHA-256 trước khi chạy.

## Dữ liệu
- **DS2:** `D2.pkl` (Zenodo 10.5281/zenodo.24154887), embedding số nguyên của 5 seed; đoạn đánh giá là các nhịp sau phút 5 (41 440 nhịp).
- **INCART, SVDB, EDB:** chỉ dùng các file kết quả theo bản ghi đã có (`results/external_rev5c/*_per_record.csv`, `results/blind_edb/blind_edb_per_record.csv`, `blind_leads_used.csv`). Các file này chứa balanced accuracy trung bình 5 seed; không chạy lại.

## Luật được phân tích
`none`, `offset_int`, `GA-R`, `head_scratch_fair` (gọi là fair), `GA-R_beta0` (GA-R với trọng số mẫu của anchor bằng 0; các thiết lập khác giữ nguyên).

## Phân tích
- **P1. Macro-F1 theo bản ghi (R3.4).**
  - Với mỗi bản ghi, xét các lớp có ≥ 10 nhịp đánh giá (cùng quy tắc với balanced accuracy).
  - F1_c = 2TP/(2TP+FP+FN), với FP tính trên mọi dự đoán của bản ghi.
  - Macro-F1 của bản ghi là trung bình F1 trên các lớp đó.
  - Mỗi bản ghi lấy trung bình trên 5 seed (và 3 lần rút nhãn nhiễu, nếu có).
- **P2. Đường cong số bản ghi bị hại (R3.4, R4.5).**
  - Đếm số bản ghi có Δ = chỉ số(luật) − chỉ số(none) < −t.
  - Ngưỡng t ∈ {0.01, 0.02, …, 0.10}.
  - Áp dụng cho cả balanced accuracy và macro-F1 theo bản ghi.
  - Điều kiện: nhãn sạch, và trung bình trên 9 điều kiện nhiễu (miss / pair / uniform × 5, 10, 20 %, mỗi điều kiện 3 lần rút; hàm `noisy_labels` như bài nộp).
- **P3. Cỡ hiệu ứng (R3.4).**
  - Δ theo bản ghi so với none: median, mean, Hodges–Lehmann (median các trung bình Walsh).
  - CI 95 % bằng bootstrap phân vị theo bản ghi, 10 000 lần lặp, `np.random.default_rng(0)`.
  - Tính cho cả hai độ đo, nhãn sạch.
- **P4. So sánh trực tiếp giữa các luật trên DS2 (R3.3).**
  - Họ kiểm định F1 gồm Wilcoxon hai phía, theo bản ghi, nhãn sạch: GA-R vs fair, GA-R vs offset_int, GA-R vs GA-R_beta0, mỗi cặp trên balanced accuracy và macro-F1.
  - 6 kiểm định, hiệu chỉnh Holm trong họ.
  - Báo cáo kèm Hodges–Lehmann và CI bootstrap của hiệu.
- **P5. Số bản ghi bị hại, GA-R vs fair (R3.3).**
  - Ở ngưỡng 0.05, balanced accuracy, nhãn sạch.
  - Kiểm định McNemar chính xác (nhị thức hai phía, p = 0.5) trên các bản ghi bị hại bởi đúng một trong hai luật.
  - Làm cho từng CSDL (DS2, INCART, SVDB, EDB) và cho bốn CSDL gộp.
  - Họ F2: 4 kiểm định theo CSDL, Holm. Phép gộp báo cáo riêng, không hiệu chỉnh.
- **P6. GA-R vs fair trên các CSDL ngoài (R3.3).**
  - Wilcoxon hai phía theo bản ghi trên balanced accuracy, cho INCART, SVDB, EDB.
  - Họ F3: 3 kiểm định, Holm; kèm Hodges–Lehmann và CI.
- **P7. Blind test theo nhóm chuyển đạo (R3.5).**
  - Nhóm: MLIII (47 bản ghi), MLI (19), ngực V1–V5 (23); D3 (1 bản ghi) chỉ mô tả.
  - Trong mỗi nhóm: GA-R vs none và offset_int vs none, Wilcoxon theo bản ghi; họ F4: 6 kiểm định, Holm.
  - Kèm số bản ghi cải thiện/giảm/bằng và median Δ.
- **P8. Bài toán 3 lớp N/S/V (R3.6).**
  - Gộp F vào V ở cả nhãn thật và dự đoán.
  - Báo cáo acc, macro-F1 (3 lớp), κ, jκ, Se/+P của S và V trên đoạn đánh giá DS2, trung bình ± SD 5 seed, cho mọi luật.
- **P9. Độ lệch chuẩn cho Bảng 4 (R3.12).** SD giữa 5 seed của Se_S, +P_S, Se_F cho mọi luật, nhãn sạch.

## Quy tắc báo cáo
- Mọi p-value đều báo cáo kèm cỡ hiệu ứng và CI.
- Kết quả không có ý nghĩa thống kê được báo cáo đúng như vậy; câu chữ trong bài sửa theo kết quả này.
- Ngưỡng ý nghĩa: p_Holm < 0.05 trong từng họ.
