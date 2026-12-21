"""Sinh notebook kv260_f2a_rev1_bspc_20261217.ipynb: đo bổ sung cho phản biện BSPC (R3.7).
M0 kênh đo; M1 suy luận có/không đọc embedding; M2 ghi thanh ghi lớp đầu ra; M3 cập nhật trọn gói (từ embedding đã lưu tới thanh ghi);
mỗi phép đo năng lượng lặp K=5 lần, nền rảnh đo trước/sau từng lần lặp -> trung bình ± SD."""
import json, os, sys
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
cells = []
def md(s): cells.append(dict(cell_type='markdown', metadata={}, source=s.strip('\n')))
def code(s): cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.strip('\n')))

md(r"""
# KV260 — đo bổ sung cho phản biện BSPC (17/12/2026)
Trả lời Reviewer 3, ý 7: cần biết độ bất định của phép đo và chi phí của việc lưu embedding và ghi thanh ghi. Notebook đo bốn mục:
- **M0. Kênh đo.** In danh sách cảm biến INA260 làm bằng chứng phép đo lấy ở nguồn K26 SOM.
- **M1. Suy luận mỗi nhịp, có và không đọc embedding (32 byte).** Cho ra chi phí lưu đệm 5 phút đầu.
- **M2. Ghi thanh ghi lớp đầu ra.** Hai trường hợp: 144 byte (GA-R) và chỉ 16 byte bias (offset_int).
- **M3. Cập nhật trọn gói cho một bản ghi.** Từ embedding đã lưu đến khi ghi xong thanh ghi, cho GA-R và offset_int, có tính cả bước ghi AXI.

Mỗi phép đo năng lượng được lặp **5 lần**, nền rảnh đo trước và sau mỗi lần, nên có trung bình ± SD. Độ trễ lấy trung vị của 300 lần chạy, sau 50 lần khởi động.

**Chuẩn bị:**
1. Chạy trong thư mục `F2A_BOARD_RUN` trên board, tức thư mục đã dùng ở phiên rev5c. Thư mục này phải có sẵn:
   - `ecg_f2a.bit`, `ecg_f2a.hwh`, `xecg_f2a_top_hw.h`;
   - `lib_ecg_f2a.py`, `lib_ecg_f2.py`, `weights_f2a.h`, `f2a_board_data.npz`;
   - `pa_adapt.py`, `rev4_methods.py`, `fair_methods.py`;
   - `rev5c_board_ref_seed3_20261029.npz`, `rev5c_board_methods_20261029.json`.
2. Tắt các tác vụ chạy nền trong terminal của Jupyter: `sudo systemctl stop unattended-upgrades apt-daily.timer apt-daily-upgrade.timer`.
3. Đóng mọi notebook khác.

Toàn bộ mất khoảng 20 phút. Kết quả ghi vào `f2a_rev1_bspc_board_20261217.json`; anh gửi lại file này.
""")
code(r"""
import time, json, gc, os, numpy as np
from pynq import Overlay, Clocks
import lib_ecg_f2a as L, pa_adapt as pa, lib_ecg_f2 as LF, rev4_methods as M, fair_methods  # noqa: F401
need = ['ecg_f2a.bit', 'ecg_f2a.hwh', 'xecg_f2a_top_hw.h', 'weights_f2a.h', 'f2a_board_data.npz',
        'rev5c_board_ref_seed3_20261029.npz', 'rev5c_board_methods_20261029.json']
miss = [f for f in need if not os.path.exists(f)]; assert not miss, f'Thiếu file: {miss}'
ol = Overlay('ecg_f2a.bit'); Clocks.fclk0_mhz = 100; print('fclk0:', Clocks.fclk0_mhz, 'MHz')
regs = L.parse_hw_header('xecg_f2a_top_hw.h'); ip = L.ECGF2A(ol.ecg_f2a_top_0.mmio, regs); mm = ip.mmio
W_G, B_G = L.parse_global_head('weights_f2a.h'); ip.write_head(W_G, B_G)
D = np.load('f2a_board_data.npz'); beats, rrs, y, rec, t = D['beats_q'], D['rr_q'], D['y'], D['rec'], D['t']
W0 = W_G.reshape(4, 32).T / 128.0; b0 = B_G / 16384.0
cal = pa.split_first(t, rec, 5); ev = ~cal; RECS = np.unique(rec)
REF = np.load('rev5c_board_ref_seed3_20261029.npz'); METH = json.load(open('rev5c_board_methods_20261029.json'))
METH = {'GA_R': METH['GA_R'], 'offset_int_tau20': METH['offset_int_tau20']}
t0 = time.perf_counter(); _, E_all, _ = ip.infer_batch(beats, rrs); _, EA, _ = ip.infer_batch(D['anc_beats_q'], D['anc_rr_q'])
print(f'Lượt lấy embedding: {time.perf_counter() - t0:.1f} s cho {len(y)} nhịp')
A = (EA / 16.0, D['anc_y']); CAL = {r: (E_all[(rec == r) & cal] / 16.0, y[(rec == r) & cal]) for r in RECS}
# kiểm nhanh bit-exact: GA-R và offset_int trên 3 bản ghi, so nhãn với tham chiếu
def adapt_regs(name, r):
    Ec, yc = CAL[r]; m = METH[name]
    return pa.head_to_registers(*M.adapt(m['method'], Ec, yc, W0, b0, A, fW=7, **m['hp']))
chk = {}
for name in METH:
    mis = 0
    for r in RECS[:3]:
        ip.write_head(*adapt_regs(name, r)); idx = np.where((rec == r) & ev)[0]
        _, _, p = ip.infer_batch(beats[idx], rrs[idx]); mis += int((p != REF[f'pred_{name}'][idx]).sum())
    chk[name] = mis
ip.write_head(W_G, B_G); print('Lệch nhãn so với tham chiếu (3 bản ghi):', chk, '-> phải bằng 0')
print('Nhịp hiệu chỉnh/bản ghi: TB', round(cal.sum() / len(RECS), 1), '| max', max(int(((rec == r) & cal).sum()) for r in RECS))
""")
md("## M0. Kênh đo công suất")
code(r"""
pm = LF.PowerMonitor(); pm.list_sensors()
SENSORS = [n for n, _, _ in pm.files] if pm.mode == 'hwmon' else list(pm.rails or {})
print('Chế độ:', pm.mode, '| kênh:', SENSORS)
""")
md("## Hàm đo dùng chung")
code(r"""
R = regs; A_ECG, A_RR, A_CTRL, A_LG, A_EMB, A_LAB = R['ECG_IN_BASE'], R['RR_IN_BASE'], R['AP_CTRL'], R['LOGITS_BASE'], R['EMB_OUT_BASE'], R['LABEL_DATA']
arr = mm.array
BQ = [L._pack_i8(b) for b in beats[:3000]]; RQ = [L._pack_i8(r) for r in rrs[:3000]]
def infer_raw(k, emb):
    arr[A_ECG // 4: A_ECG // 4 + 90] = BQ[k]; arr[A_RR // 4: A_RR // 4 + 2] = RQ[k]
    mm.write(A_CTRL, 1)
    while not (mm.read(A_CTRL) & 0x6): pass
    lg = np.array(arr[A_LG // 4: A_LG // 4 + 4]); e = np.array(arr[A_EMB // 4: A_EMB // 4 + 8]) if emb else None
    return lg, e, mm.read(A_LAB)
def lat_median(fn, n=300, warm=50):
    for _ in range(warm): fn()
    ts = []
    for _ in range(n):
        t1 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t1)
    return float(np.median(ts) * 1e3), float(np.percentile(ts, 25) * 1e3), float(np.percentile(ts, 75) * 1e3)
def energy_block(fn, n_per_call, min_seconds=15):
    gc.collect(); time.sleep(1)
    _, st = pm.measure(fn, period=0.05, min_seconds=min_seconds)
    return dict(seconds=st['seconds'], n_ops=st['reps'] * n_per_call, p_mean_w=st['p_mean_w'], n_samples=st['n_samples'])
""")
md("## M1, M2. Độ trễ (trung vị của 300 lần)")
code(r"""
LAT = {}
k = [0]
def nxt(): k[0] = (k[0] + 1) % 3000; return k[0]
LAT['infer_with_emb_ms'] = lat_median(lambda: infer_raw(nxt(), True))
LAT['infer_no_emb_ms'] = lat_median(lambda: infer_raw(nxt(), False))
WW, WB = L._pack_i8(W_G), (B_G & 0xFFFFFFFF).astype(np.uint32)
def write144(): arr[R['HEAD_W_BASE'] // 4: R['HEAD_W_BASE'] // 4 + 32] = WW; arr[R['HEAD_B_BASE'] // 4: R['HEAD_B_BASE'] // 4 + 4] = WB
def write16(): arr[R['HEAD_B_BASE'] // 4: R['HEAD_B_BASE'] // 4 + 4] = WB
LAT['write_144B_ms'] = lat_median(write144, n=1000, warm=100); LAT['write_16B_ms'] = lat_median(write16, n=1000, warm=100)
for name in METH:
    rr0 = RECS[0]
    def full(name=name, r=rr0): ip.write_head(*adapt_regs(name, r))
    LAT[f'update_full_{name}_rec{rr0}_ms'] = lat_median(full, n=30 if name == 'GA_R' else 300, warm=3 if name == 'GA_R' else 50)
ip.write_head(W_G, B_G)
for kk, v in LAT.items(): print(f'{kk:36s} trung vị {v[0]:.4f} ms  (IQR {v[1]:.4f}–{v[2]:.4f})')
""")
md("## M1–M3. Năng lượng: 5 lần lặp, nền rảnh trước/sau mỗi lần (≈ 15 phút)")
code(r"""
TASKS = {
  'infer_with_emb': (lambda: [infer_raw(i, True) for i in range(3000)], 3000),
  'infer_no_emb': (lambda: [infer_raw(i, False) for i in range(3000)], 3000),
  'write_144B': (lambda: [write144() for _ in range(20000)], 20000),
  'write_16B': (lambda: [write16() for _ in range(20000)], 20000),
  'update_full_GA_R': (lambda: [ip.write_head(*adapt_regs('GA_R', r)) for r in RECS], len(RECS)),
  'update_full_offset_int': (lambda: [ip.write_head(*adapt_regs('offset_int_tau20', r)) for r in RECS], len(RECS)),
}
K = 5; IDLE = [pm.baseline(seconds=10)]; RUNS = {kk: [] for kk in TASKS}
for rep in range(K):
    for kk, (fn, n) in TASKS.items():
        RUNS[kk].append(energy_block(fn, n))
    ip.write_head(W_G, B_G)
    IDLE.append(pm.baseline(seconds=10)); print(f'lần lặp {rep + 1}/{K} xong, nền {IDLE[-1]:.3f} W')
EN = {}
for kk, runs in RUNS.items():
    e = []
    for rep, rr_ in enumerate(runs):
        idle = (IDLE[rep] + IDLE[rep + 1]) / 2; dp = rr_['p_mean_w'] - idle
        rr_.update(p_idle_w=idle, p_active_w=dp, t_per_op_ms=rr_['seconds'] / rr_['n_ops'] * 1e3, energy_mJ_per_op=dp * rr_['seconds'] / rr_['n_ops'] * 1e3)
        e.append(rr_['energy_mJ_per_op'])
    e = np.array(e); dps = np.array([r['p_active_w'] for r in runs])
    EN[kk] = dict(energy_mJ_mean=float(e.mean()), energy_mJ_sd=float(e.std(ddof=1)), energy_mJ_min=float(e.min()), energy_mJ_max=float(e.max()),
                  p_active_w_mean=float(dps.mean()), p_active_w_sd=float(dps.std(ddof=1)), t_per_op_ms=float(np.mean([r['t_per_op_ms'] for r in runs])), runs=runs)
    print(f"{kk:24s} {EN[kk]['t_per_op_ms']:10.4f} ms/lần | +{EN[kk]['p_active_w_mean']:.3f} ± {EN[kk]['p_active_w_sd']:.3f} W | "
          f"{EN[kk]['energy_mJ_mean']:.5f} ± {EN[kk]['energy_mJ_sd']:.5f} mJ/lần")
print('Nền rảnh qua các lần (W):', np.round(IDLE, 4), '| trôi max-min:', round(max(IDLE) - min(IDLE), 4))
""")
md("## Tổng hợp và lưu")
code(r"""
ncal = np.array([int(((rec == r) & cal).sum()) for r in RECS])
d_emb_mJ = EN['infer_with_emb']['energy_mJ_mean'] - EN['infer_no_emb']['energy_mJ_mean']
d_emb_ms = LAT['infer_with_emb_ms'][0] - LAT['infer_no_emb_ms'][0]
SUM = dict(calib_beats_mean=float(ncal.mean()), calib_beats_max=int(ncal.max()),
           emb_buffer_bytes_mean=float(ncal.mean() * 32), emb_buffer_bytes_max=int(ncal.max() * 32),
           emb_read_extra_ms_per_beat=d_emb_ms, emb_read_extra_mJ_per_beat=d_emb_mJ,
           emb_read_extra_mJ_per_record=float(d_emb_mJ * ncal.mean()),
           write_144B_mJ=EN['write_144B']['energy_mJ_mean'], write_16B_mJ=EN['write_16B']['energy_mJ_mean'],
           update_full_GA_R_mJ=EN['update_full_GA_R']['energy_mJ_mean'], update_full_offset_int_mJ=EN['update_full_offset_int']['energy_mJ_mean'],
           infer_mJ_per_beat=EN['infer_with_emb']['energy_mJ_mean'], infer_mJ_per_beat_sd=EN['infer_with_emb']['energy_mJ_sd'])
for kk, v in SUM.items(): print(f'{kk:32s} {v}')
json.dump(dict(fclk_mhz=Clocks.fclk0_mhz, check_mismatch=chk, sensors=SENSORS, mode=pm.mode, latency_ms=LAT, energy=EN, idle_w=IDLE, summary=SUM,
               methods=METH, K=K, date='2026-12-17'),
          open('f2a_rev1_bspc_board_20261217.json', 'w'), indent=1, default=float, ensure_ascii=False)
print('Đã lưu f2a_rev1_bspc_board_20261217.json')
""")
nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')), nbformat=4, nbformat_minor=5)
for c in nb['cells']:
    c['source'] = [l + '\n' for l in c['source'].split('\n')]; c['source'][-1] = c['source'][-1].rstrip('\n')
json.dump(nb, open(os.path.join(OUT, 'kv260_f2a_rev1_bspc_20261217.ipynb'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('ok')
