"""P12 (phụ lục 2): bản ghi được lợi / bị hại, seed 3, mô tả. python run_P12_records.py"""
import numpy as np, pandas as pd, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import *
OUT = '/home/claude/w/rev1/out_rev1_20261217'
B = np.load('/home/claude/w/zen/large_files_for_zenodo/embeddings/f2a_board_data.npz')
assert np.array_equal(B['y'], y) and np.array_equal(B['rec'], rec)
s = 3; E = D2['seeds'][s]['E']
PR = np.load(f'{OUT}/ds2_clean_predictions.npz'); order = np.argsort(rec[ev], kind='stable')
evidx = np.where(ev)[0][order]                       # chỉ số toàn cục theo thứ tự dự đoán
pred = {n: np.full(len(y), -1) for n in ['none', 'GA-R', 'offset_int', 'head_scratch_fair']}
for n in pred: pred[n][evidx] = PR[f'{n}|s{s}'][0]
RECS4 = [200, 222, 232, 213]; CL = ['N', 'S', 'V', 'F']; COL = ['#4C72B0', '#DD8452', '#C44E52', '#55A868']
info = {}
fig, ax = plt.subplots(3, 4, figsize=(16, 11))
for j, r in enumerate(RECS4):
    m = rec == r; me = m & ev; mc = m & cal
    t = (np.arange(360) - 162) / 180.0
    for c in range(4):
        k = me & (y == c)
        if k.sum() >= 5:
            w = B['beats_q'][k] / 64.0; mu, sd = w.mean(0), w.std(0)
            ax[0, j].plot(t, mu, color=COL[c], label=f'{CL[c]} (n={k.sum()})'); ax[0, j].fill_between(t, mu - sd, mu + sd, color=COL[c], alpha=0.15)
    ax[0, j].set_title(f'Record {r}: calibration N/S/V/F = ' + '/'.join(str(int((mc & (y == c)).sum())) for c in range(4)), fontsize=10)
    ax[0, j].set_xlabel('Time from R peak (s)'); ax[0, j].legend(fontsize=8)
    Z = E[me] - E[me].mean(0); U, S_, Vt = np.linalg.svd(Z, full_matrices=False); Pc = Z @ Vt[:2].T
    Pcal = (E[mc] - E[me].mean(0)) @ Vt[:2].T
    for c in range(4):
        k = y[me] == c
        if k.any(): ax[1, j].scatter(Pc[k, 0], Pc[k, 1], s=5, color=COL[c], alpha=0.5, label=CL[c])
    ax[1, j].scatter(Pcal[:, 0], Pcal[:, 1], s=14, facecolors='none', edgecolors='k', linewidths=0.5, label='calibration')
    ax[1, j].set_title('PCA of embeddings (evaluation beats)', fontsize=10); ax[1, j].legend(fontsize=7, markerscale=2)
    rows = []
    for n in pred:
        cm = np.zeros((4, 4), int); np.add.at(cm, (y[me], pred[n][me]), 1); rows.append((n, cm))
        se = [cm[c, c] / cm[c].sum() if cm[c].sum() >= 10 else np.nan for c in range(4)]
        info.setdefault(int(r), {})[n] = dict(cm=cm.tolist(), balacc=float(np.nanmean(se)))
    ax[2, j].axis('off')
    txt = ''
    for n, cm in rows:
        txt += f'{n}  (bal.acc {info[int(r)][n]["balacc"]:.3f})\n' + '\n'.join('  ' + CL[c] + ': ' + ' '.join(f'{v:5d}' for v in cm[c]) for c in range(4) if cm[c].sum()) + '\n'
    ax[2, j].text(0, 1, 'True \\ predicted  N S V F\n' + txt, va='top', family='monospace', fontsize=8)
    info[int(r)]['cal_counts'] = [int((mc & (y == c)).sum()) for c in range(4)]
    info[int(r)]['eval_counts'] = [int((me & (y == c)).sum()) for c in range(4)]
plt.tight_layout(); plt.savefig(f'{OUT}/P12_records_seed3.png', dpi=150); plt.savefig(f'{OUT}/P12_records_seed3.pdf')
json.dump(info, open(f'{OUT}/P12_records_seed3.json', 'w'), indent=1)
for r in RECS4: print(r, info[r]['cal_counts'], info[r]['eval_counts'], {n: round(info[r][n]['balacc'], 3) for n in pred})
