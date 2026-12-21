# 05_board/ecg_f2a_rev1_bspc_20261217: đo bổ sung cho phản biện BSPC (Reviewer 3, ý 7)

## Mục đích
Bổ sung hai thứ reviewer yêu cầu:
- **Độ bất định của phép đo năng lượng:** mỗi phép đo lặp 5 lần, nền rảnh đo trước và sau mỗi lần.
- **Chi phí trước đây chưa tính:**
  - đọc và lưu embedding trong 5 phút đầu;
  - ghi thanh ghi lớp đầu ra, 144 byte hoặc 16 byte;
  - cập nhật trọn gói từ embedding đã lưu đến khi ghi xong thanh ghi.

## Cách chạy
1. Trên board, dùng lại thư mục `F2A_BOARD_RUN` của phiên rev5c (29/10).
   - Nếu thư mục đó thiếu `pa_adapt.py`, `rev4_methods.py`, `fair_methods.py`, `rev5c_board_ref_seed3_20261029.npz` hoặc `rev5c_board_methods_20261029.json`, chép các file đó từ `planA\05_board\ecg_f2a_rev5c_20261029\`.
2. Tải `kv260_f2a_rev1_bspc_20261217.ipynb` lên thư mục `F2A_BOARD_RUN` qua JupyterLab: bấm nút **Upload**, mũi tên lên trên thanh bên trái.
3. Tắt cập nhật tự động. Mở **File → New → Terminal**, rồi chạy:
   `sudo systemctl stop unattended-upgrades apt-daily.timer apt-daily-upgrade.timer`
4. Đóng mọi notebook khác.
5. Mở notebook và chọn **Run → Run All Cells**. Notebook chạy khoảng 15–20 phút.

## Kết quả cần kiểm tra
- Ô đầu tiên phải in `Lệch nhãn so với tham chiếu (3 bản ghi): {'GA_R': 0, 'offset_int_tau20': 0}`.
- Khi xong, notebook sinh ra `f2a_rev1_bspc_board_20261217.json`. Anh tải file này về (chuột phải → **Download**) và chép vào thư mục này trên Drive.

Notebook được sinh bằng `make_nb_board_rev1.py` và đã chạy thử với IP giả lập trên máy tính: kiểm bit-exact cho 0 nhãn lệch.
