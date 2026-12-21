# Phụ lục 3 của protocol hậu kiểm (20/12/2026)

Viết sau góp ý của thầy ngày 20/12 và trước khi chạy P14.

**Lý do.** Kiểm định 1 so với 36 bản ghi (P5) coi mọi bản ghi là độc lập, trong khi nhiều bản ghi lấy từ cùng một bệnh nhân. Không chọn lại cấu hình nào.

## P14. Kiểm định số bản ghi bị hại ở mức bệnh nhân, GA-R so với fair

**Ánh xạ bản ghi → bệnh nhân:**
- **DS2:** 22 bản ghi, 22 bệnh nhân. Bản ghi 201 và 202 cùng một người, nhưng 201 nằm trong DS1.
- **INCART:** 75 bản ghi, 32 bệnh nhân, theo `files-patients-diagnoses.txt` của PhysioNet. Ánh xạ hiện là bản tạm (đọc qua công cụ web). Cần đối chiếu với trường patient trong các file `.hea` trước khi đưa vào bài.
- **SVDB:** 78 bản ghi. Tài liệu không cho ánh xạ bệnh nhân, nên mỗi bản ghi tạm coi là một đơn vị; giới hạn này sẽ nêu trong bài.
- **EDB:** 90 bản ghi, 79 bệnh nhân. Dùng 7 nhóm đã dùng trong Table S10 (`blind_edb_subject_posthoc_20261109`).

**Định nghĩa bị hại ở mức bệnh nhân:**
- **H-mean (định nghĩa chính):** trung bình Δ balanced accuracy trên các bản ghi của bệnh nhân < −0,05.
- **H-any (bổ sung):** có ít nhất một bản ghi của bệnh nhân có Δ < −0,05.

**Kiểm định:**
- McNemar chính xác giữa GA-R và fair trên các bệnh nhân bị hại bởi đúng một luật, làm cho từng CSDL và cho 4 CSDL gộp. Họ F5 gồm 4 kiểm định theo CSDL, hiệu chỉnh Holm.
- Bổ sung Wilcoxon trên Δ(GA-R − fair) trung bình theo bệnh nhân, từng CSDL và gộp.

## Đối chiếu p-value GA-R so với offset_int trên DS2 (không chạy mới)

Cùng một kiểm định Wilcoxon theo bản ghi, nhãn sạch, p chưa hiệu chỉnh = 0,0079.
- Bài nộp (Table S3): Holm trong họ 10 điều kiện nhãn (sạch + 9 nhiễu), cho p_Holm = 0,079.
- P4: Holm trong họ 6 kiểm định, cho p_Holm = 0,040.

Bài sửa giữ họ 10 điều kiện của bài nộp làm kết quả chính (p_Holm = 0,079, không có ý nghĩa). Họ P4 chỉ là hậu kiểm.
