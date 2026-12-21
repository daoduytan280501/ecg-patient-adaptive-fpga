import sys, json, pickle, numpy as np
R='/home/claude/w/repo/ecg-patient-adaptive-fpga'
sys.path.insert(0, R+'/adaptation')
import pa_adapt as pa, rev4_methods as M, rev4_data as rd, fair_methods  # noqa
D2 = pickle.load(open('/home/claude/w/zen/large_files_for_zenodo/D2.pkl','rb'))
y, rec, cal, ev = D2['y'], D2['rec'], D2['cal'], D2['ev']
SEL = json.load(open(R+'/protocol/locked/ds1_selected_rev5b_20261025.json'))['selected']
SELJ = json.load(open(R+'/protocol/locked/e13_selected.json'))
METH = {'none': ('none', {}), 'offset_int': ('offset_int', SEL['offset_int']['hp']),
        'GA-R': ('GA-S', SEL['GA-R']['hp']), 'head_scratch_fair': ('head_scratch_fair', SELJ['S_rob']['hp']),
        'GA-R_beta0': ('GA-S', dict(SEL['GA-R']['hp'], beta=0.0))}
SEEDS = rd.SEEDS; RECS = sorted(np.unique(rec))
def runm(meth, hp, s, ycal=None, A=None):
    S = D2['seeds'][s]; A = (S['A'], rd.ANC_Y) if A is None else A
    return M.run(S['E'], y, rec, cal, ev, S['W0'], S['b0'], A, meth, fW=S['fw'], y_cal=ycal, **hp)
