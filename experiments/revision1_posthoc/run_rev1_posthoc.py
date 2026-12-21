"""Phân tích hậu kiểm bản sửa BSPC vòng 1 (protocol_rev1_posthoc_20261217.md, P1–P9).
Chạy: python run_rev1_posthoc.py  (NumPy; cấu hình khóa, không chọn tham số)."""
import json, os, time, numpy as np, pandas as pd
from scipy.stats import wilcoxon, binomtest
from common import *

OUT = '/home/claude/w/rev1/out_rev1_20261217'; os.makedirs(OUT, exist_ok=True)
RES = R + '/results'
RULES = ['offset_int', 'GA-R', 'head_scratch_fair', 'GA-R_beta0']
CONDS = [(k, p, r) for k in ('miss', 'pair', 'uniform') for p in (0.05, 0.10, 0.20) for r in range(3)]
THR = np.round(np.arange(0.01, 0.1001, 0.01), 2)
log = open(f'{OUT}/log.txt', 'w')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n')

def rec_scores(y_, p_, r_, min_beats=10):
    """balanced accuracy và macro-F1 theo bản ghi (lớp có >= min_beats nhịp)."""
    out = {}
    for r in np.unique(r_):
        m = r_ == r; yy, pp = y_[m], p_[m]; se, f1 = [], []
        for c in range(4):
            k = yy == c
            if k.sum() < min_beats: continue
            tp = ((pp == c) & k).sum(); fn = k.sum() - tp; fp = ((pp == c) & ~k).sum()
            se.append(tp / k.sum()); f1.append(2 * tp / (2 * tp + fp + fn))
        out[int(r)] = (np.mean(se) if se else np.nan, np.mean(f1) if f1 else np.nan)
    return out

def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, k in enumerate(o): run = max(run, (len(ps) - i) * ps[k]); adj[k] = min(run, 1)
    return adj

def hl(d):
    d = np.asarray(d); i, j = np.triu_indices(len(d)); return float(np.median((d[i] + d[j]) / 2))

def boot_ci(d, fn, B=10000):
    rng = np.random.default_rng(0); d = np.asarray(d); n = len(d)
    v = np.array([fn(d[rng.integers(0, n, n)]) for _ in range(B)])
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

def wtest(a, b):
    d = a - b; ok = ~np.isnan(d); d = d[ok]
    p = float(wilcoxon(a[ok], b[ok]).pvalue) if (np.abs(d) > 1e-12).any() else 1.0
    lo, hi = boot_ci(d, hl)
    return dict(n=int(ok.sum()), improved=int((d > 1e-9).sum()), degraded=int((d < -1e-9).sum()), tied=int((np.abs(d) <= 1e-9).sum()),
                median=float(np.median(d)), mean=float(np.mean(d)), HL=hl(d), HL_lo=lo, HL_hi=hi, p=p)

t0 = time.time()
# ---------------- chạy DS2: sạch (lưu dự đoán) + nhiễu ----------------
PRED, BA, F1, GROSS, GROSS3 = {}, {}, {}, [], []
def nsv(a): a = a.copy(); a[a == 3] = 2; return a
def m3(y_, p_):
    yy, pp = nsv(y_), nsv(p_); cm = np.zeros((3, 3)); np.add.at(cm, (yy, pp), 1); n = cm.sum(); acc = np.trace(cm) / n
    se = [cm[c, c] / cm[c].sum() for c in range(3)]; pv = [cm[c, c] / cm[:, c].sum() if cm[:, c].sum() else 0 for c in range(3)]
    f1 = [2 * s * q / (s + q) if s + q else 0 for s, q in zip(se, pv)]
    pe = (cm.sum(0) * cm.sum(1)).sum() / n ** 2; k = (acc - pe) / (1 - pe)
    return dict(acc=acc, macroF1=np.mean(f1), kappa=k, jk=k / 2 + (se[1] + se[2] + pv[1] + pv[2]) / 8, Se_S=se[1], PP_S=pv[1], Se_V=se[2], PP_V=pv[2])
for name in ['none'] + RULES:
    meth, hp = METH[name]
    for s in SEEDS:
        y_, p_, r_ = runm(meth, hp, s); PRED[(name, s)] = (y_, p_, r_)
        sc = rec_scores(y_, p_, r_); BA[(name, s, 'clean')] = {r: v[0] for r, v in sc.items()}; F1[(name, s, 'clean')] = {r: v[1] for r, v in sc.items()}
        m = pa.metrics(y_, p_)
        GROSS.append(dict(method=name, seed=s, acc=m['acc'], macroF1=m['macroF1'], kappa=m['kappa'], jk=m['jk'],
                          **{f'Se_{c}': m['Se'][c] for c in pa.CLASSES}, **{f'PP_{c}': m['PP'][c] for c in pa.CLASSES}))
        GROSS3.append(dict(method=name, seed=s, **m3(y_, p_)))
        if name == 'none': continue
        for kind, p, rep in CONDS:
            y2, p2, r2 = runm(meth, hp, s, M.noisy_labels(y, cal, s, kind, p, rep)); sc = rec_scores(y2, p2, r2)
            key = (name, s, f'{kind}|{p}|{rep}'); BA[key] = {r: v[0] for r, v in sc.items()}; F1[key] = {r: v[1] for r, v in sc.items()}
    P(name, 'xong', round(time.time() - t0), 's')
np.savez_compressed(f'{OUT}/ds2_clean_predictions.npz', **{f'{n}|s{s}': np.stack([PRED[(n, s)][1]]) for n in ['none'] + RULES for s in SEEDS},
                    y=PRED[('none', 1)][0], rec=PRED[('none', 1)][2])

def recvec(D, name, conds):
    return np.array([np.nanmean([D[(name, s, c)][r] for s in SEEDS for c in conds]) for r in RECS])
CLEAN = ['clean']; NOISE = [f'{k}|{p}|{r}' for k, p, r in CONDS]
NOISE_BY = {f'{k}|{p}': [f'{k}|{p}|{r}' for r in range(3)] for k in ('miss', 'pair', 'uniform') for p in (0.05, 0.10, 0.20)}

# ---------------- P9 + P8: bảng tổng ----------------
G = pd.DataFrame(GROSS); G.to_csv(f'{OUT}/P9_gross_rows.csv', index=False)
P9 = G.groupby('method').agg(['mean', 'std'])[['jk', 'macroF1', 'Se_S', 'PP_S', 'Se_F', 'PP_F']].round(3); P9.to_csv(f'{OUT}/P9_gross_mean_sd.csv'); P('P9\n', P9.to_string())
G3 = pd.DataFrame(GROSS3); P8 = G3.groupby('method').agg(['mean', 'std']).drop(columns='seed').round(3); P8.to_csv(f'{OUT}/P8_NSV_mean_sd.csv'); P('P8 N/S/V\n', P8.to_string())

# ---------------- P1, P2, P3 ----------------
base = {'balacc': recvec(BA, 'none', CLEAN), 'macroF1': recvec(F1, 'none', CLEAN)}
pd.DataFrame({'rec': RECS, 'none_balacc': base['balacc'], 'none_macroF1': base['macroF1'],
              **{f'{n}_{mt}': recvec(D, n, CLEAN) for n in RULES for mt, D in (('balacc', BA), ('macroF1', F1))}}).to_csv(f'{OUT}/P1_record_scores_clean.csv', index=False)
curve = []
for n in RULES:
    for mt, D in (('balacc', BA), ('macroF1', F1)):
        dc = recvec(D, n, CLEAN) - base[mt]
        dn = [recvec(D, n, NOISE_BY[c]) - base[mt] for c in NOISE_BY]
        for t in THR:
            curve.append(dict(method=n, metric=mt, t=t, harmed_clean=int((dc < -t).sum()), harmed_noisy_mean=float(np.mean([(d < -t).sum() for d in dn]))))
CV = pd.DataFrame(curve); CV.to_csv(f'{OUT}/P2_harm_curve.csv', index=False)
P('P2 (t=0.05)\n', CV[CV.t == 0.05].to_string())
eff = []
for n in RULES:
    for mt, D in (('balacc', BA), ('macroF1', F1)):
        r = wtest(recvec(D, n, CLEAN), base[mt]); r.update(method=n, metric=mt, ref='none'); eff.append(r)
EF = pd.DataFrame(eff); EF.to_csv(f'{OUT}/P3_effect_vs_none.csv', index=False); P('P3\n', EF.round(4).to_string())

# ---------------- P4 ----------------
p4 = []
for other in ['head_scratch_fair', 'offset_int', 'GA-R_beta0']:
    for mt, D in (('balacc', BA), ('macroF1', F1)):
        r = wtest(recvec(D, 'GA-R', CLEAN), recvec(D, other, CLEAN)); r.update(method='GA-R', ref=other, metric=mt); p4.append(r)
P4 = pd.DataFrame(p4); P4['p_holm'] = holm(P4.p); P4.to_csv(f'{OUT}/P4_GAR_direct_DS2.csv', index=False); P('P4\n', P4.round(4).to_string())

# ---------------- P5, P6: CSDL ngoài ----------------
EXT = {'INCART': RES + '/external_rev5c/ext_rev5c_incartdb_per_record.csv', 'SVDB': RES + '/external_rev5c/ext_rev5c_svdb_per_record.csv',
       'EDB': RES + '/blind_edb/blind_edb_per_record.csv'}
BAX = {'DS2': {n: recvec(BA, n, CLEAN) for n in ['none'] + RULES}}
for db, f in EXT.items():
    T = pd.read_csv(f, index_col=0); BAX[db] = {n: T[f'{n}|balacc'].values for n in ['none', 'offset_int', 'GA-R', 'head_scratch_fair']}
p5, allg, allf = [], [], []
for db, V in BAX.items():
    hg = (V['GA-R'] - V['none'] < -0.05); hf = (V['head_scratch_fair'] - V['none'] < -0.05)
    ok = ~np.isnan(V['none']); hg, hf = hg & ok, hf & ok
    b, c = int((hg & ~hf).sum()), int((~hg & hf).sum())
    p5.append(dict(db=db, n=int(ok.sum()), harmed_GAR=int(hg.sum()), harmed_fair=int(hf.sum()), only_GAR=b, only_fair=c,
                   p=float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0)); allg.append((b, c))
P5 = pd.DataFrame(p5); P5['p_holm'] = holm(P5.p)
B, C = sum(x[0] for x in allg), sum(x[1] for x in allg)
P5 = pd.concat([P5, pd.DataFrame([dict(db='pooled (4 DB)', n=int(P5.n.sum()), harmed_GAR=int(P5.harmed_GAR.sum()), harmed_fair=int(P5.harmed_fair.sum()),
                                       only_GAR=B, only_fair=C, p=float(binomtest(B, B + C, 0.5).pvalue), p_holm=np.nan)])])
P5.to_csv(f'{OUT}/P5_harm_GAR_vs_fair.csv', index=False); P('P5\n', P5.to_string())
p6 = []
for db in ['INCART', 'SVDB', 'EDB']:
    r = wtest(BAX[db]['GA-R'], BAX[db]['head_scratch_fair']); r.update(db=db); p6.append(r)
P6 = pd.DataFrame(p6); P6['p_holm'] = holm(P6.p)
pool = wtest(np.concatenate([BAX[d]['GA-R'] for d in BAX]), np.concatenate([BAX[d]['head_scratch_fair'] for d in BAX])); pool.update(db='pooled (4 DB)', p_holm=np.nan)
P6 = pd.concat([P6, pd.DataFrame([pool])]); P6.to_csv(f'{OUT}/P6_GAR_vs_fair_external.csv', index=False); P('P6\n', P6.round(4).to_string())

# ---------------- P7: blind theo chuyển đạo ----------------
L = pd.read_csv(RES + '/blind_edb/blind_leads_used.csv', index_col=0).iloc[:, 0]
T = pd.read_csv(EXT['EDB'], index_col=0); grp = L.reindex(T.index).map(lambda s: 'chest' if str(s).startswith('V') else s)
p7 = []
for g in ['MLIII', 'MLI', 'chest']:
    m = (grp == g).values
    for n in ['GA-R', 'offset_int']:
        r = wtest(T[f'{n}|balacc'].values[m], T['none|balacc'].values[m]); r.update(group=g, method=n,
             harmed=int(((T[f'{n}|balacc'].values - T['none|balacc'].values)[m] < -0.05).sum()),
             none_mean=float(np.nanmean(T['none|balacc'].values[m])), rule_mean=float(np.nanmean(T[f'{n}|balacc'].values[m]))); p7.append(r)
P7 = pd.DataFrame(p7); P7['p_holm'] = holm(P7.p)
d3 = T[(grp == 'D3').values][['none|balacc', 'GA-R|balacc', 'offset_int|balacc', 'head_scratch_fair|balacc']]
P7.to_csv(f'{OUT}/P7_blind_by_lead.csv', index=False); P('P7\n', P7.round(4).to_string(), '\nD3:\n', d3.round(3).to_string())
P('xong', round(time.time() - t0), 's')
