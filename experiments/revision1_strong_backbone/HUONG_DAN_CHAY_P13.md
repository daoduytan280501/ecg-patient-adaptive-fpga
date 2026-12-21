# Hướng dẫn chạy P13 trên máy RTX A2000

**Thời gian dự kiến:**
- cài đặt: 10–15 phút;
- chạy thử: khoảng 5 phút;
- chạy thật: khoảng 2–4 giờ. Máy phải bật suốt thời gian chạy; có thể để qua đêm.

**Thư mục mã:** `H:\My Drive\ECG_FPGA_1DCNN\planA\06_eval\rev_bspc_R1_20261217\P13_code\`

Thư mục này gồm `run_p13.py`, thư mục `lib\`, protocol và file SHA. Protocol đã khóa SHA-256 trước khi chạy.

## Bước 1. Mở PowerShell
Bấm phím **Windows**, gõ `powershell`, bấm Enter. Mọi lệnh dưới đây dán vào cửa sổ này.

## Bước 2. Kiểm tra Python (chỉ làm lần đầu)
```powershell
py -3.11 --version
```
- Nếu hiện `Python 3.11.x`, sang bước 3.
- Nếu báo lỗi: tải Python 3.11 (Windows installer 64-bit) tại https://www.python.org/downloads/release/python-3119/. Khi cài, **tích ô "Add python.exe to PATH"**, rồi mở lại PowerShell và chạy lại lệnh trên.

## Bước 3. Tạo môi trường và cài thư viện (chỉ làm lần đầu)
Môi trường đặt ở ổ C để Google Drive không phải đồng bộ hàng nghìn file. Dán lần lượt từng lệnh:
```powershell
py -3.11 -m venv C:\venv_p13
C:\venv_p13\Scripts\python -m pip install --upgrade pip
C:\venv_p13\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
C:\venv_p13\Scripts\python -m pip install numpy scipy pandas wfdb
C:\venv_p13\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Lệnh cuối phải in ra `True NVIDIA RTX A2000 ...`.
- Nếu in `False`: cập nhật driver NVIDIA (GeForce Experience hoặc nvidia.com), khởi động lại máy, rồi chạy lại lệnh cuối.

## Bước 4. Chạy thử (~5 phút, kết quả không dùng)
```powershell
cd "H:\My Drive\ECG_FPGA_1DCNN\planA\06_eval\rev_bspc_R1_20261217\P13_code"
C:\venv_p13\Scripts\python run_p13.py --mitdb "H:/My Drive/mitdb_extracted/mit-bih-arrhythmia-database-1.0.0" --out "H:/My Drive/ECG_FPGA_1DCNN/planA/06_eval/rev_bspc_R1_20261217/P13_strong_backbone" --quick
```
- Dòng đầu phải ghi `thiết bị cuda NVIDIA RTX A2000`.
- Dòng thứ hai phải ghi `DS1 50957 ... DS2 49649 ... hiệu chỉnh 8209`.
- Cuối cùng in `==== XONG`.
- Kết quả chạy thử nằm trong thư mục `P13_strong_backbone_QUICK_TEST` (để nguyên, không dùng).

## Bước 5. Chạy thật
Cùng cửa sổ PowerShell, chạy đúng lệnh ở bước 4 nhưng **bỏ `--quick`**:
```powershell
C:\venv_p13\Scripts\python run_p13.py --mitdb "H:/My Drive/mitdb_extracted/mit-bih-arrhythmia-database-1.0.0" --out "H:/My Drive/ECG_FPGA_1DCNN/planA/06_eval/rev_bspc_R1_20261217/P13_strong_backbone"
```
- Mỗi lần huấn luyện xong một fold, màn hình in một dòng `CV {...}`. Tổng cộng có 45 dòng CV, sau đó 10 mô hình cuối và phần đánh giá DS2.
- Trong lúc chạy, **không tắt máy và không cho máy ngủ**: Settings → System → Power → Sleep: Never.

## Nếu bị ngắt (mất điện, lỡ đóng cửa sổ)
Mở PowerShell, chạy lại `cd ...` của bước 4 rồi chạy lại lệnh ở bước 5. Script bỏ qua các phần đã xong (ghi trong `cv_rows.jsonl` và các file `final_*.pt`) và chạy tiếp.

## Khi xong
Màn hình in `==== XONG ...`. Anh báo tôi là được; tôi đọc thẳng các file trong `P13_strong_backbone\`:
- `selection_DS1.json`
- `ds2_summary.csv`
- `ds2_gain_vs_none.csv`
- `log.txt`
