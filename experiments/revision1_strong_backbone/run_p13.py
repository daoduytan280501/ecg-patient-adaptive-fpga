"""P13 (protocol_P13_strong_backbone_20261217.md): hiệu chỉnh trên backbone toàn cục mạnh hơn.
Chạy (một lệnh, tự tiếp tục nếu bị ngắt):
    python run_p13.py --mitdb "H:/My Drive/mitdb_extracted/mit-bih-arrhythmia-database-1.0.0" --out "H:/My Drive/ECG_FPGA_1DCNN/planA/06_eval/rev_bspc_R1_20261217/P13_strong_backbone"
Thử nhanh (vài phút, chỉ để kiểm tra chạy được, KHÔNG dùng số liệu):  thêm  --quick
"""
import os, sys, json, time, argparse, platform
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'lib'))
import torch, torch.nn as nn, torch.nn.functional as F
import pa_adapt as pa, rev4_methods as M, fair_methods  # noqa: F401
import pc_pre_int as pp
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument('--mitdb', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--seeds', default='1,2,3,4,5'); ap.add_argument('--quick', action='store_true')
args = ap.parse_args()
OUT = args.out + ('_QUICK_TEST' if args.quick else ''); os.makedirs(OUT, exist_ok=True)
SEEDS = [int(s) for s in args.seeds.split(',')]
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
LOG = open(os.path.join(OUT, 'log.txt'), 'a', encoding='utf-8')
def P(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()

DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234]
NC = 4; LR, MAX_EP, BATCH, PAT, CAP = 5e-4, 50, 512, 10, 25.0
if args.quick: MAX_EP, PAT = 2, 1
RR_DIV = np.array([1.5, 1.5, 1.5, 2.0, 2.0, 2.0, 2.0, 2.0], np.float32)
rr_norm = lambda R: (R[:, :8] / RR_DIV).clip(0, 3.9).astype(np.float32)
HP = {'none': ('none', {}), 'offset_int': ('offset_int', dict(tau=20, fbits=8)),
      'GA-R': ('GA-S', dict(beta=0.1, cap=1.0, trust=0.5, lr=0.05)),
      'head_scratch_fair': ('head_scratch_fair', dict(lr=0.05, epochs=300, cap=1.0, lam=0.0, absent='fix'))}

# ------------------------------------------------------------------ dữ liệu
def load(recs, name):
    f = os.path.join(OUT, f'data_{name}.npz')
    if os.path.exists(f):
        z = np.load(f); return z['X'], z['R'], z['y'], z['rec'], z['T']
    parts = [pp.extract_both(r, args.mitdb) for r in recs]
    cat = lambda k: np.concatenate([p[k] for p in parts])
    X, R, y, rec, T = cat('X_f32').astype(np.float32), cat('R_f32').astype(np.float32), cat('y'), cat('rec'), cat('T')
    np.savez_compressed(f, X=X, R=R, y=y, rec=rec, T=T); return X, R, y, rec, T

def make_folds(recs_y, k=3):
    order = sorted([r for r in recs_y if r != 208], key=lambda r: -(np.sum(recs_y[r] == 1) * 5 + np.sum(recs_y[r] == 2)))
    folds, loadv = [[] for _ in range(k)], np.zeros((k, 2))
    for r in order:
        j = int(np.argmin(loadv[:, 0] * 5 + loadv[:, 1])); folds[j].append(r); loadv[j] += [np.sum(recs_y[r] == 1), np.sum(recs_y[r] == 2)]
    return folds

# ------------------------------------------------------------------ mô hình
class F2(nn.Module):
    def __init__(s):
        super().__init__()
        s.c = nn.ModuleList([nn.Conv1d(1, 16, 7, padding='same'), nn.Conv1d(16, 32, 5, padding='same'), nn.Conv1d(32, 32, 5, padding='same')])
        s.rr = nn.Linear(8, 16); s.d1 = nn.Linear(45 * 32 + 16, 32); s.head = nn.Linear(32, NC)
    def embed(s, x, r):
        for c in s.c: x = F.max_pool1d(F.relu(c(x)), 2)
        x = x.transpose(1, 2).flatten(1)                           # thứ tự (vị trí, kênh) như Keras Flatten
        return F.relu(s.d1(torch.cat([x, F.relu(s.rr(r))], 1)))
    def forward(s, x, r): return s.head(s.embed(x, r))

class F2Wide(nn.Module):
    def __init__(s):
        super().__init__()
        ch = [(1, 32, 7), (32, 64, 5), (64, 64, 5), (64, 64, 5)]
        s.c = nn.ModuleList([nn.Conv1d(a, b, k, padding='same') for a, b, k in ch])
        s.rr = nn.Linear(8, 32); s.d0 = nn.Linear(22 * 64 + 32, 64); s.d1 = nn.Linear(64, 32); s.head = nn.Linear(32, NC)
    def embed(s, x, r):
        for c in s.c: x = F.max_pool1d(F.relu(c(x)), 2)
        x = x.transpose(1, 2).flatten(1)
        return F.relu(s.d1(F.relu(s.d0(torch.cat([x, F.relu(s.rr(r))], 1)))))
    def forward(s, x, r): return s.head(s.embed(x, r))

class RB(nn.Module):
    def __init__(s, a, b, st):
        super().__init__()
        s.c1 = nn.Conv1d(a, b, 7, stride=st, padding=3, bias=False); s.b1 = nn.BatchNorm1d(b)
        s.c2 = nn.Conv1d(b, b, 7, padding=3, bias=False); s.b2 = nn.BatchNorm1d(b)
        s.sk = nn.Sequential(nn.Conv1d(a, b, 1, stride=st, bias=False), nn.BatchNorm1d(b)) if (a != b or st != 1) else nn.Identity()
    def forward(s, x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sk(x))

class ResNet(nn.Module):
    def __init__(s):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv1d(1, 32, 15, padding=7, bias=False), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2))
        s.blocks = nn.Sequential(RB(32, 32, 1), RB(32, 64, 2), RB(64, 64, 1), RB(64, 128, 2), RB(128, 128, 1))
        s.rr = nn.Sequential(nn.Linear(8, 32), nn.ReLU()); s.d0 = nn.Linear(256 + 32, 64); s.dp = nn.Dropout(0.2)
        s.d1 = nn.Linear(64, 32); s.head = nn.Linear(32, NC)
    def embed(s, x, r):
        x = s.blocks(s.stem(x)); x = torch.cat([x.mean(2), x.amax(2)], 1)
        return F.relu(s.d1(s.dp(F.relu(s.d0(torch.cat([x, s.rr(r)], 1))))))
    def forward(s, x, r): return s.head(s.embed(x, r))

CANDS = {'f2': F2, 'f2wide': F2Wide, 'resnet': ResNet}

def class_weights_effective(y, beta=0.999, max_ratio=10.0):
    cnt = np.maximum(np.bincount(y, minlength=NC), 1)
    w = (1 - beta) / (1 - np.power(beta, cnt)); w = w / w.min(); w = np.minimum(w, max_ratio)
    return w / np.mean(w[np.bincount(y, minlength=NC) > 0])

def focal(logits, y, alpha, gamma=2.0):
    lp = F.log_softmax(logits, 1).gather(1, y[:, None])[:, 0]
    return (-alpha[y] * (1 - lp.exp()) ** gamma * lp).mean()

def augment(x, g):
    B, _, L = x.shape
    s = float(torch.empty(1).uniform_(0.9, 1.1, generator=g)); nL = int(round(L * s))
    y = F.interpolate(x, size=nL, mode='linear', align_corners=False)
    if nL > L: d = (nL - L) // 2; y = y[:, :, d:d + L]
    elif nL < L: d = L - nL; y = F.pad(y, ((d) // 2, d - d // 2), mode='reflect')
    dev = x.device
    scale = torch.empty(B, 1, 1).uniform_(0.85, 1.15, generator=g).to(dev)
    noise = (torch.randn(y.shape, generator=g) * 0.02).to(dev)
    t = (torch.arange(L, dtype=torch.float32) / L)[None, None].to(dev)
    amp = torch.empty(B, 1, 1).uniform_(-0.08, 0.08, generator=g).to(dev)
    fr = torch.empty(B, 1, 1).uniform_(0.2, 1.0, generator=g).to(dev); ph = torch.empty(B, 1, 1).uniform_(0, 6.28, generator=g).to(dev)
    sh = int(torch.randint(-4, 5, (1,), generator=g))
    y = torch.roll(y, sh, dims=2)
    return torch.clamp(y * scale + noise + amp * torch.sin(2 * np.pi * fr * t + ph), -1.98, 1.98)

def macro_f1(y, p):
    f = []
    for c in range(NC):
        if (y == c).sum() == 0: continue
        tp = ((y == c) & (p == c)).sum(); se = tp / (y == c).sum(); pv = tp / max((p == c).sum(), 1)
        f.append(2 * se * pv / (se + pv) if se + pv else 0.0)
    return float(np.mean(f))

def tune_bias(logits, y, iters=3, grid=np.linspace(-3, 3, 61)):
    off = np.zeros(NC); best = macro_f1(y, logits.argmax(1)); present = set(np.unique(y).tolist())
    for _ in range(iters):
        for c in [c for c in range(1, NC) if c in present]:
            for gv in grid:
                o = off.copy(); o[c] = gv; f = macro_f1(y, (logits + o).argmax(1))
                if f > best + 1e-6: best, off = f, o
    return off, best

@torch.no_grad()
def predict(model, X, R, what='logits'):
    model.eval(); out = []
    for i in range(0, len(X), 4096):
        x = torch.from_numpy(X[i:i + 4096, None]).to(DEV); r = torch.from_numpy(rr_norm(R[i:i + 4096])).to(DEV)
        out.append((model(x, r) if what == 'logits' else model.embed(x, r)).float().cpu().numpy())
    return np.concatenate(out)

def train(cand, X, R, y, epochs, seed, val=None):
    torch.manual_seed(seed); np.random.seed(seed); g = torch.Generator().manual_seed(seed)
    if args.quick: X, R, y = X[::10], R[::10], y[::10]
    model = CANDS[cand]().to(DEV)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.99), use_buffers=True)
    opt = torch.optim.Adam(model.parameters(), LR)
    alpha = torch.tensor(class_weights_effective(y, max_ratio=CAP), dtype=torch.float32, device=DEV)
    Xt = torch.from_numpy(X[:, None]).to(DEV); Rt = torch.from_numpy(rr_norm(R)).to(DEV); yt = torch.from_numpy(y.astype(np.int64)).to(DEV)
    best, wait, n = (-1.0, 0, None), 0, len(y)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n, generator=g).to(DEV)
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            loss = focal(model(augment(Xt[idx], g), Rt[idx]), yt[idx], alpha)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); ema.update_parameters(model)
        if val is not None:
            f = macro_f1(val[2], predict(ema.module, val[0], val[1]).argmax(1))
            if f > best[0]: best, wait = (f, ep + 1, {k: v.detach().clone() for k, v in ema.module.state_dict().items()}), 0
            else:
                wait += 1
                if wait >= PAT: break
    if val is not None: ema.module.load_state_dict(best[2]); return ema.module, best[1], best[0]
    return ema.module, epochs, None

# ------------------------------------------------------------------ chạy
t0 = time.time()
P('==== P13 bắt đầu', 'thiết bị', DEV, torch.cuda.get_device_name(0) if DEV == 'cuda' else platform.processor(), 'torch', torch.__version__, '| quick' if args.quick else '')
X1, R1, y1, g1, T1 = load(DS1, 'DS1'); X2, R2, y2, g2, T2 = load(DS2, 'DS2')
cal2 = pa.split_calibration(T2, g2, 5); ev2 = ~cal2
P('DS1', len(y1), np.bincount(y1).tolist(), '| DS2', len(y2), np.bincount(y2).tolist(), '| hiệu chỉnh', int(cal2.sum()))
assert len(y1) == 50957 and len(y2) == 49649 and int(cal2.sum()) == 8209, 'Dữ liệu không khớp bài nộp — kiểm tra đường dẫn --mitdb'
folds = make_folds({r: y1[g1 == r] for r in DS1})
if args.quick: SEEDS = SEEDS[:1]

# Pha 1: CV trên DS1
CVF = os.path.join(OUT, 'cv_rows.jsonl')
done = set()
if os.path.exists(CVF):
    for l in open(CVF, encoding='utf-8'):
        d = json.loads(l); done.add((d['cand'], d['seed'], d['fold']))
for cand in CANDS:
    for s in SEEDS:
        for k, V in enumerate(folds):
            if (cand, s, k) in done: continue
            t1 = time.time(); vm = np.isin(g1, V)
            m, ep, f1 = train(cand, X1[~vm], R1[~vm], y1[~vm], MAX_EP, s, val=(X1[vm], R1[vm], y1[vm]))
            off, f1o = tune_bias(predict(m, X1[vm], R1[vm]), y1[vm])
            row = dict(cand=cand, seed=s, fold=k, epoch=ep, f1=f1, f1_offset=f1o, offset=off.tolist(), minutes=(time.time() - t1) / 60,
                       params=int(sum(p.numel() for p in m.parameters())))
            open(CVF, 'a', encoding='utf-8').write(json.dumps(row) + '\n'); P('CV', row)
rows = [json.loads(l) for l in open(CVF, encoding='utf-8')]
rows = [r for r in rows if r['seed'] in SEEDS]
cv = {c: float(np.mean([r['f1'] for r in rows if r['cand'] == c])) for c in CANDS}
cvo = {c: float(np.mean([r['f1_offset'] for r in rows if r['cand'] == c])) for c in CANDS}
chosen = max(['f2wide', 'resnet'], key=lambda c: cv[c])
SEL = dict(cv_macroF1=cv, cv_macroF1_with_offset=cvo, chosen=chosen, chosen_beats_f2=cv[chosen] > cv['f2'],
           params={c: [r['params'] for r in rows if r['cand'] == c][0] for c in CANDS})
json.dump(SEL, open(os.path.join(OUT, 'selection_DS1.json'), 'w'), indent=1); P('CHỌN', SEL)

# Pha 2: mô hình cuối + Pha 3: đánh giá DS2
def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, k in enumerate(o): run = max(run, (len(ps) - i) * ps[k]); adj[k] = min(run, 1)
    return adj
absent = M.absent_mask(y2, g2, cal2, ev2); RECS = sorted(DS2)
gross, recba = [], {}
for cand in ['f2', chosen]:
    for s in SEEDS:
        mf = os.path.join(OUT, f'final_{cand}_s{s}.pt'); rr = [r for r in rows if r['cand'] == cand and r['seed'] == s]
        ep = int(round(np.mean([r['epoch'] for r in rr]))); off = np.mean([r['offset'] for r in rr], 0)
        if os.path.exists(mf):
            m = CANDS[cand]().to(DEV); m.load_state_dict(torch.load(mf, map_location=DEV))
        else:
            t1 = time.time(); m, _, _ = train(cand, X1, R1, y1, ep, s); torch.save(m.state_dict(), mf)
            P('cuối', cand, 'seed', s, 'epoch', ep, f'{(time.time() - t1) / 60:.1f} phút')
        E2 = predict(m, X2, R2, 'emb').astype(np.float64)
        ai = pa.sample_anchor_idx(y1, np.ones(len(y1), bool), m=25, seed=s)
        A = (predict(m, X1[ai], R1[ai], 'emb').astype(np.float64), y1[ai])
        W0 = m.head.weight.detach().cpu().numpy().T.astype(np.float64); b0 = m.head.bias.detach().cpu().numpy().astype(np.float64) + off
        np.savez_compressed(os.path.join(OUT, f'emb_{cand}_s{s}.npz'), E=E2, A=A[0], yA=A[1], W0=W0, b0=b0)
        for name, (meth, hp) in HP.items():
            y_, p_, r_ = M.run(E2, y2, g2, cal2, ev2, W0, b0, A, meth, quant=False, **hp)
            mt = pa.metrics(y_, p_); ab = absent & (y_ != 0)
            gross.append(dict(backbone=cand, seed=s, method=name, acc=mt['acc'], macroF1=mt['macroF1'], kappa=mt['kappa'], jk=mt['jk'],
                              **{f'Se_{c}': mt['Se'][c] for c in pa.CLASSES}, **{f'PP_{c}': mt['PP'][c] for c in pa.CLASSES},
                              absent_n=int(ab.sum()), absent_hit=int((p_[ab] == y_[ab]).sum())))
            sc = pa.per_record_scores(y_, p_, r_); recba[(cand, name, s)] = [sc[r]['balacc'] for r in RECS]
        P('DS2', cand, 'seed', s, {g['method']: round(g['jk'], 4) for g in gross if g['backbone'] == cand and g['seed'] == s})
import pandas as pd
G = pd.DataFrame(gross); G.to_csv(os.path.join(OUT, 'ds2_gross_rows.csv'), index=False)
summ = G.groupby(['backbone', 'method'])[['acc', 'macroF1', 'kappa', 'jk', 'Se_S', 'PP_S', 'Se_V', 'PP_V', 'Se_F', 'PP_F']].agg(['mean', 'std']).round(4)
summ.to_csv(os.path.join(OUT, 'ds2_summary.csv'))
res = []
for cand in ['f2', chosen]:
    base = np.nanmean([recba[(cand, 'none', s)] for s in SEEDS], 0)
    jk0 = G[(G.backbone == cand) & (G.method == 'none')].jk.mean()
    for name in ['offset_int', 'GA-R', 'head_scratch_fair']:
        v = np.nanmean([recba[(cand, name, s)] for s in SEEDS], 0); d = v - base; ok = ~np.isnan(d)
        gg = G[(G.backbone == cand) & (G.method == name)]
        res.append(dict(backbone=cand, method=name, jk=gg.jk.mean(), d_jk=gg.jk.mean() - jk0, improved=int((d[ok] > 1e-9).sum()),
                        degraded=int((d[ok] < -1e-9).sum()), median_d=float(np.median(d[ok])), harmed_005=int((d[ok] < -0.05).sum()),
                        absent_Se=gg.absent_hit.sum() / max(gg.absent_n.sum(), 1),
                        p=float(wilcoxon(v[ok], base[ok]).pvalue) if (np.abs(d[ok]) > 1e-12).any() else 1.0))
Rz = pd.DataFrame(res); Rz['p_holm'] = np.concatenate([holm(Rz[Rz.backbone == c].p.values) for c in ['f2', chosen]])
Rz.to_csv(os.path.join(OUT, 'ds2_gain_vs_none.csv'), index=False)
pd.set_option('display.width', 200)
P('\n' + summ.xs('jk', axis=1, level=0).to_string()); P('\n' + Rz.round(4).to_string())
json.dump(dict(selection=SEL, seeds=SEEDS, device=DEV, minutes=(time.time() - t0) / 60, quick=args.quick),
          open(os.path.join(OUT, 'run_info.json'), 'w'), indent=1)
P('==== XONG', f'{(time.time() - t0) / 60:.1f} phút. Gửi thư mục', OUT)
