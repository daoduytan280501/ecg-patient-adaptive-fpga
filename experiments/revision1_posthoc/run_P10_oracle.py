"""P10 (phụ lục 1): lớp cuối 'oracle' trên backbone cố định. python run_P10_oracle.py"""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from common import *
OUT = '/home/claude/w/rev1/out_rev1_20261217'
PR = np.load(f'{OUT}/ds2_clean_predictions.npz')

def fit(X, yy, lam=1e-3):
    cnt = np.bincount(yy, minlength=4).astype(float); pres = cnt > 0
    cw = np.where(pres, cnt.sum() / (4 * np.maximum(cnt, 1)), 0.0); sw = cw[yy] / cw[yy].sum(); Y = np.eye(4)[yy]
    d = X.shape[1]
    def f(th):
        W = th[:d * 4].reshape(d, 4); b = th[d * 4:]; Z = X @ W + b; Z = Z - Z.max(1, keepdims=True)
        lse = np.log(np.exp(Z).sum(1)); L = (sw * (lse - (Z * Y).sum(1))).sum() + lam / 2 * (W ** 2).sum()
        P_ = np.exp(Z - lse[:, None]); G = (P_ - Y) * sw[:, None]
        return L, np.concatenate([(X.T @ G + lam * W).ravel(), G.sum(0)])
    th = minimize(f, np.zeros(d * 4 + 4), jac=True, method='L-BFGS-B', options=dict(maxiter=500)).x
    W, b = th[:d * 4].reshape(d, 4), th[d * 4:].copy(); b[~pres] = -1e3
    return W, b

def balacc(yy, pp, rr):
    out = []
    for r in np.unique(rr):
        m = rr == r; se = [(pp[m & (yy == c)] == c).mean() for c in range(4) if (m & (yy == c)).sum() >= 10]
        out.append(np.mean(se) if se else np.nan)
    return float(np.nanmean(out))

rows = []
for s in SEEDS:
    S = D2['seeds'][s]; E = S['E']; sd = E.std()
    yE, rE = y[ev], rec[ev]                      # thứ tự giống đầu ra của M.run (theo bản ghi tăng dần)
    order = np.argsort(rec[ev], kind='stable'); assert np.array_equal(rE[order], PR['rec'])
    Eev = E[ev][order]; yev = yE[order]; rev = rE[order]; tev = D2['t'][ev][order]
    gar = PR[f'GA-R|s{s}'][0]; non = PR[f'none|s{s}'][0]
    H2 = np.zeros(len(yev), bool); p_split = np.full(len(yev), -1); p_ins = np.zeros(len(yev), int)
    for r in np.unique(rev):
        m = np.where(rev == r)[0]; half = m[len(m) // 2:]; H2[half] = True
        tr_cal = np.where((rec == r) & cal)[0]
        Xtr = np.concatenate([E[tr_cal], Eev[m[:len(m) // 2]]]) / sd; ytr = np.concatenate([y[tr_cal], yev[m[:len(m) // 2]]])
        W, b = fit(Xtr, ytr); p_split[half] = np.argmax(Eev[half] / sd @ W + b, 1)
        W, b = fit(Eev[m] / sd, yev[m]); p_ins[m] = np.argmax(Eev[m] / sd @ W + b, 1)
    for name, pp, msk in [('none (H2)', non, H2), ('GA-R (H2)', gar, H2), ('oracle_split (H2)', p_split, H2),
                          ('none (all eval)', non, np.ones_like(H2)), ('oracle_insample (all eval)', p_ins, np.ones_like(H2))]:
        m = pa.metrics(yev[msk], pp[msk])
        rows.append(dict(seed=s, method=name, jk=m['jk'], macroF1=m['macroF1'], Se_S=m['Se']['S'], PP_S=m['PP']['S'],
                         Se_V=m['Se']['V'], Se_F=m['Se']['F'], rec_balacc=balacc(yev[msk], pp[msk], rev[msk])))
    print('seed', s, 'xong', flush=True)
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/P10_oracle_rows.csv', index=False)
T = D.groupby('method').agg(['mean', 'std']).drop(columns='seed').round(3); T.to_csv(f'{OUT}/P10_oracle_summary.csv'); print(T.to_string())
