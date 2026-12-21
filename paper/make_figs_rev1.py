"""Hinh cho ban sua BSPC vong 1 (20/12/2026): fig_cm (chu to + thanh mau), fig_harm_threshold (P2), fig_cases (P12)."""
import numpy as np, pandas as pd, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Nimbus Roman', 'DejaVu Serif'],
                     'font.size': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'pdf.fonttype': 42, 'ps.fonttype': 42})
OUT = '/home/claude/w/rev/figs/'; O1 = '/home/claude/w/rev1/out_rev1_20261217/'
CL = ['N', 'S', 'V', 'F']; COL = ['#4C72B0', '#DD8452', '#C44E52', '#55A868']
PR = np.load(O1 + 'ds2_clean_predictions.npz'); order = np.argsort(rec[ev], kind='stable')
yev = y[ev][order]
# ---- fig_cm, seed 3 (integer reference = board, label for label)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)
for j, (n, t) in enumerate([('none', '(a) none'), ('offset_int', '(b) offset\\_int'.replace('\\', '')), ('GA-R', '(c) GA-R')]):
    p = PR[f'{n}|s3'][0]; cm = np.zeros((4, 4), int); np.add.at(cm, (yev, p), 1)
    r = cm / cm.sum(1, keepdims=True)
    im = ax[j].imshow(r, cmap='Blues', vmin=0, vmax=1)
    for a in range(4):
        for b in range(4):
            ax[j].text(b, a, f'{cm[a, b]}', ha='center', va='center', fontsize=9,
                       color='white' if r[a, b] > 0.55 else 'black')
    ax[j].set_xticks(range(4)); ax[j].set_xticklabels(CL); ax[j].set_yticks(range(4)); ax[j].set_yticklabels(CL)
    ax[j].set_xlabel('Predicted'); ax[j].set_title(t)
    if j == 0: ax[j].set_ylabel('True')
cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label('Row-normalised rate')
fig.savefig(OUT + 'fig_cm.pdf'); fig.savefig(OUT + 'fig_cm.png', dpi=200); plt.close(fig)
# ---- fig_harm_threshold
H = pd.read_csv(O1 + 'P2_harm_curve.csv')
NM = {'GA-R': 'GA-R', 'GA-R_beta0': 'GA-R, zero anchor weights', 'head_scratch_fair': 'head_scratch (fair)', 'offset_int': 'offset_int'}
ST = {'GA-R': ('C3', 'o', '-'), 'GA-R_beta0': ('C1', 's', '--'), 'head_scratch_fair': ('C0', '^', '-.'), 'offset_int': ('C2', 'd', ':')}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), constrained_layout=True, sharey=True)
for j, (mt, tt) in enumerate([('balacc', '(a) Balanced accuracy'), ('macroF1', '(b) Record-wise macro-F1')]):
    for m in NM:
        d = H[(H.method == m) & (H.metric == mt)].sort_values('t'); c, mk, ls = ST[m]
        ax[j].plot(d.t, d.harmed_clean, color=c, marker=mk, ls=ls, ms=3.5, label=NM[m])
    ax[j].axvline(0.05, color='grey', lw=0.6, ls=':'); ax[j].set_xlabel('Deterioration threshold $t$')
    ax[j].set_title(tt); ax[j].grid(alpha=0.3)
ax[0].set_ylabel('Harmed DS2 records (of 22)'); ax[1].legend(fontsize=7.5, frameon=False)
fig.savefig(OUT + 'fig_harm_threshold.pdf'); fig.savefig(OUT + 'fig_harm_threshold.png', dpi=200); plt.close(fig)
# ---- fig_cases (P12)
B = np.load('/home/claude/w/zen/large_files_for_zenodo/embeddings/f2a_board_data.npz')
J = json.load(open(O1 + 'P12_records_seed3.json')); E = D2['seeds'][3]['E']
RECS4 = [232, 213, 222, 200]; LAB = {232: 'separable S, many S labels', 213: 'F gained, many false F', 222: 'S absent from calibration', 200: 'S rare in calibration'}
fig, ax = plt.subplots(3, 4, figsize=(7.4, 7.0), constrained_layout=True)
t = (np.arange(360) - 162) / 180.0
MN = [('none', 'none'), ('offset_int', 'offset_int'), ('GA-R', 'GA-R'), ('head_scratch_fair', 'fair')]
for j, r in enumerate(RECS4):
    m = rec == r; me = m & ev; mc = m & cal; I = J[str(r)]
    for c in range(4):
        k = me & (y == c)
        if k.sum() >= 5:
            w = B['beats_q'][k] / 64.0; mu, sd = w.mean(0), w.std(0)
            ax[0, j].plot(t, mu, color=COL[c], lw=0.9, label=f'{CL[c]} ({k.sum()})'); ax[0, j].fill_between(t, mu - sd, mu + sd, color=COL[c], alpha=0.15, lw=0)
    ax[0, j].set_title(f'({"abcd"[j]}) Record {r}\n{LAB[r]}\ncalib. N/S/V/F: ' + '/'.join(map(str, I['cal_counts'])), fontsize=7)
    ax[0, j].set_xlabel('Time from R peak (s)'); ax[0, j].legend(fontsize=6, frameon=False, loc='upper left', handlelength=1)
    Z = E[me] - E[me].mean(0); _, _, Vt = np.linalg.svd(Z, full_matrices=False); Pc = Z @ Vt[:2].T
    Pcal = (E[mc] - E[me].mean(0)) @ Vt[:2].T
    for c in range(4):
        k = y[me] == c
        if k.any(): ax[1, j].scatter(Pc[k, 0], Pc[k, 1], s=2, color=COL[c], alpha=0.45, label=CL[c], rasterized=True)
    ax[1, j].scatter(Pcal[:, 0], Pcal[:, 1], s=7, facecolors='none', edgecolors='k', linewidths=0.35, label='calib.', rasterized=True)
    ax[1, j].set_xlabel('PC 1')
    if j == 1: ax[1, j].legend(fontsize=6.5, markerscale=2, frameon=False, loc='upper left')
    if j == 0: ax[1, j].set_ylabel('PC 2 (evaluation embeddings)')
    present = [c for c in range(4) if I['eval_counts'][c] >= 10]; x = np.arange(len(present)); wdt = 0.2
    for q, (n, lab) in enumerate(MN):
        cm = np.array(I[n]['cm']); se = [cm[c, c] / cm[c].sum() for c in present]
        ax[2, j].bar(x + (q - 1.5) * wdt, se, wdt, label=lab, color=['0.6', 'C2', 'C3', 'C0'][q])
    ax[2, j].set_xticks(x); ax[2, j].set_xticklabels([f'{CL[c]}' for c in present]); ax[2, j].set_ylim(0, 1.05)
    ax[2, j].set_title('Bal. acc. ' + ' / '.join(f'{I[n]["balacc"]:.2f}' for n, _ in MN), fontsize=6.5)
    ax[2, j].set_xlabel('Class'); 
    if j == 0: ax[2, j].set_ylabel('Sensitivity')
h, l = ax[2, 0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncol=4, fontsize=7.5, frameon=False)
fig.savefig(OUT + 'fig_cases.pdf', dpi=300); fig.savefig(OUT + 'fig_cases.png', dpi=200); plt.close(fig)
print('ok')
