"""P14 (phụ lục 3): số bệnh nhân bị hại, GA-R so với fair. python run_P14_patient_level.py"""
import numpy as np, pandas as pd, json
from scipy.stats import wilcoxon, binomtest
OUT = '/home/claude/w/rev1/out_rev1_20261217'; RES = '/home/claude/w/repo/ecg-patient-adaptive-fpga/results'
inc_groups = {1:(1,2),2:(3,5),3:(6,7),4:(8,8),5:(9,11),6:(12,14),7:(15,15),8:(16,17),9:(18,19),10:(20,22),11:(23,24),12:(25,26),13:(27,28),14:(29,32),15:(33,34),16:(35,37),
              17:(38,39),18:(40,41),19:(42,43),20:(44,46),21:(47,48),22:(49,50),23:(51,53),24:(54,56),25:(57,58),26:(59,61),27:(62,64),28:(65,67),29:(68,69),30:(70,71),31:(72,73),32:(74,75)}
inc_map = {f'I{i:02d}': p for p, (a, b) in inc_groups.items() for i in range(a, b + 1)}
assert len(inc_map) == 75
edb_groups = [['e0118','e0119','e0120','e0121','e0122'],['e0123','e0124','e0125','e0126'],['e0129','e0133'],['e0136','e0139'],['e0147','e0148'],['e0154','e0155'],['e0162','e0163']]
edb_map = {r: g[0] for g in edb_groups for r in g}
def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, k in enumerate(o): run = max(run, (len(ps) - i) * ps[k]); adj[k] = min(run, 1)
    return adj
DB = {}
P1 = pd.read_csv(f'{OUT}/P1_record_scores_clean.csv')
DB['DS2'] = pd.DataFrame({'rec': P1.rec.astype(str), 'none': P1.none_balacc, 'GA-R': P1['GA-R_balacc'], 'fair': P1['head_scratch_fair_balacc']})
for name, f in [('INCART', '/external_rev5c/ext_rev5c_incartdb_per_record.csv'), ('SVDB', '/external_rev5c/ext_rev5c_svdb_per_record.csv'), ('EDB', '/blind_edb/blind_edb_per_record.csv')]:
    T = pd.read_csv(RES + f, index_col=0)
    DB[name] = pd.DataFrame({'rec': [str(i).split('/')[-1] for i in T.index], 'none': T['none|balacc'].values, 'GA-R': T['GA-R|balacc'].values, 'fair': T['head_scratch_fair|balacc'].values})
mapf = {'DS2': lambda r: r, 'INCART': lambda r: inc_map[r], 'SVDB': lambda r: r, 'EDB': lambda r: edb_map.get(r, r)}
rows, tot = [], {'mean': [0, 0], 'any': [0, 0]}; allw = []
for db, T in DB.items():
    T = T.dropna(subset=['none']).copy(); T['pat'] = [mapf[db](r) for r in T.rec]
    T['dg'] = T['GA-R'] - T['none']; T['df'] = T['fair'] - T['none']
    G = T.groupby('pat').agg(dg=('dg', 'mean'), df=('df', 'mean'), anyg=('dg', lambda v: (v < -0.05).any()), anyf=('df', lambda v: (v < -0.05).any()), n=('dg', 'size'))
    r = dict(db=db, records=len(T), patients=len(G))
    for d, (hg, hf) in {'mean': (G.dg < -0.05, G.df < -0.05), 'any': (G.anyg, G.anyf)}.items():
        b, c = int((hg & ~hf).sum()), int((~hg & hf).sum()); tot[d][0] += b; tot[d][1] += c
        r.update({f'{d}_harmed_GAR': int(hg.sum()), f'{d}_harmed_fair': int(hf.sum()), f'{d}_only_GAR': b, f'{d}_only_fair': c,
                  f'{d}_p': float(binomtest(b, b + c).pvalue) if b + c else 1.0})
    w = (G.dg - G.df).values; allw.append(w)
    r.update(w_median=float(np.median(w)), w_p=float(wilcoxon(w).pvalue)); rows.append(r)
R_ = pd.DataFrame(rows)
for d in ['mean', 'any']: R_[f'{d}_p_holm'] = holm(R_[f'{d}_p'])
pool = dict(db='pooled', records=int(R_.records.sum()), patients=int(R_.patients.sum()))
for d in ['mean', 'any']:
    b, c = tot[d]; pool.update({f'{d}_harmed_GAR': int(R_[f'{d}_harmed_GAR'].sum()), f'{d}_harmed_fair': int(R_[f'{d}_harmed_fair'].sum()),
                                f'{d}_only_GAR': b, f'{d}_only_fair': c, f'{d}_p': float(binomtest(b, b + c).pvalue)})
w = np.concatenate(allw); pool.update(w_median=float(np.median(w)), w_p=float(wilcoxon(w).pvalue))
R_ = pd.concat([R_, pd.DataFrame([pool])]); R_.to_csv(f'{OUT}/P14_patient_level.csv', index=False)
pd.set_option('display.width', 250); print(R_.round(6).to_string())
