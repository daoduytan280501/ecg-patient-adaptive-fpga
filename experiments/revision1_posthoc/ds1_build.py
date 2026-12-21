"""Trích DS1 bằng pipeline exp4 (pc_pre_int.extract_both) và lưu cache."""
import numpy as np, os
from common import *
import pc_pre_int as pp
MIT = '/mnt/user-data/uploads/mitdb_extracted/mit-bih-arrhythmia-database-1.0.0'
parts = [pp.extract_both(r, MIT) for r in rd.DS1]
cat = lambda k: np.concatenate([p[k] for p in parts])
np.savez_compressed('/home/claude/w/rev1/ds1_exp4_cache.npz', Xq=cat('Xq_f'), R=cat('R_f32'), y=cat('y'), rec=cat('rec'), T=cat('T'))
print(len(cat('y')), np.bincount(cat('y')))
