import sys, time, numpy as np
sys.argv = ['x', '--mitdb', '/mnt/user-data/uploads/mitdb_extracted/mit-bih-arrhythmia-database-1.0.0', '--out', '/home/claude/w/p13/sanity_out']
src = open('/home/claude/w/p13/run_p13.py', encoding='utf-8').read().split('# ------------------------------------------------------------------ chạy')[0]
exec(src)
X1, R1, y1, g1, T1 = load(DS1, 'DS1')
folds = make_folds({r: y1[g1 == r] for r in DS1}); vm = np.isin(g1, folds[0]); t = time.time()
m, ep, f1 = train('f2', X1[~vm], R1[~vm], y1[~vm], MAX_EP, 1, val=(X1[vm], R1[vm], y1[vm]))
off, f1o = tune_bias(predict(m, X1[vm], R1[vm]), y1[vm])
print('F2-torch fold0 seed1: epoch', ep, 'macroF1', round(f1, 4), 'with offset', round(f1o, 4), f'{(time.time()-t)/60:.1f} min', flush=True)
