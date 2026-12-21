"""P11 (phụ lục 2): độ nhạy GA-R theo lần rút anchor. python run_P11_anchor_resample.py"""
import numpy as np, pandas as pd, json, time
from common import *
import hw_ref as hw, pc_pre_int as pp
OUT = '/home/claude/w/rev1/out_rev1_20261217'
Z = np.load('/home/claude/w/rev1/ds1_exp4_cache.npz'); Xq, R1, y1 = Z['Xq'], Z['R'], Z['y']
M_ = R + '/models/global_f2'; meth, hp = METH['GA-R']
CONDS = [(k, p, r) for k in ('miss', 'pair', 'uniform') for p in (0.05, 0.10, 0.20) for r in range(3)]
absent = M.absent_mask(y, rec, cal, ev)
def balvec(y_, p_, r_):
    sc = pa.per_record_scores(y_, p_, r_); return np.array([sc[r]['balacc'] for r in RECS], float)
ANC = {}
for s in SEEDS:
    q = json.load(open(f'{M_}/F2_rr8_str_s{s}_quant.json')); qcfg = q['qcfg']; fe = qcfg['dense_1']
    P_ = hw.quantize_params(rd.load_weights(f'{M_}/F2_rr8_str_s{s}.keras'), qcfg)
    for d in range(0, 11):
        ai = pa.sample_anchor_idx(y1, np.ones(len(y1), bool), m=25, seed=s if d == 0 else 1000 * s + d)
        A = hw.forward_emb_int(Xq[ai], pp.rr_float_q(R1[ai], qcfg['rr']), P_, qcfg) / 2.0 ** fe
        if d == 0: assert np.allclose(A, D2['seeds'][s]['A'])
        ANC[(s, d)] = (A, y1[ai])
base = np.nanmean([balvec(*runm('none', {}, s)) for s in SEEDS], 0)
rows, t0 = [], time.time()
for d in range(0, 11):
    jk, hit, n, bv = [], 0, 0, []
    noisy = {c: [] for c in CONDS}
    for s in SEEDS:
        y_, p_, r_ = runm(meth, hp, s, A=ANC[(s, d)]); jk.append(pa.metrics(y_, p_)['jk']); bv.append(balvec(y_, p_, r_))
        ab = absent & (y_ != 0); n += ab.sum(); hit += (p_[ab] == y_[ab]).sum()
        for c in CONDS:
            y2, p2, r2 = runm(meth, hp, s, M.noisy_labels(y, cal, s, *c), A=ANC[(s, d)]); noisy[c].append(balvec(y2, p2, r2))
    hc = int((base - np.nanmean(bv, 0) > 0.05).sum())
    hn = np.mean([int((base - np.nanmean([v for c in CONDS if c[:2] == kp for v in noisy[c]], 0) > 0.05).sum())
                  for kp in {c[:2] for c in CONDS}])
    rows.append(dict(draw=d, original=(d == 0), jk=float(np.mean(jk)), absent_Se=hit / n, harm_clean=hc, harm_noisy_mean=float(hn)))
    print(rows[-1], round(time.time() - t0), 's', flush=True)
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/P11_anchor_resample.csv', index=False)
N = D[~D.original]
print('10 lần rút mới:\n', N[['jk', 'absent_Se', 'harm_clean', 'harm_noisy_mean']].describe().round(4).to_string())
