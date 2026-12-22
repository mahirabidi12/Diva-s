# Use our reader ONLY as a final sibling tie-breaker (the public precedent: mixing hurt, tie-breaking helped).
import sys, numpy as np, pandas as pd, itertools
from scipy.special import log_softmax
sys.path.insert(0, 'src'); from common import LABELS, recover_groups, assign, bacc
tr = pd.read_csv('data/train.csv'); st = np.load('data/oof/stack_oof.npz'); S = st['lp'].astype(float); y = st['y']; folds = st['folds']; g = tr.prompt_id.values
Q = np.load('feats/oof_cands.npz')['q06pq17_centered']
fam = np.array([l.split('-')[0] for l in LABELS]); same_fam = fam[:, None] == fam[None, :]
PAIRS = {'all siblings': None, 'gemini flash only': {('gemini-3.6-flash','gemini-3.7-flash'),('gemini-3.7-flash','gemini-3.8-flash'),('gemini-3.6-flash','gemini-3.8-flash')},
         'gpt-5.6 only': {('gpt-5.6-luna','gpt-5.6-sol'),('gpt-5.6-sol','gpt-5.6-terra'),('gpt-5.6-luna','gpt-5.6-terra')}}
def pair_ok(a, b, pairs):
    if pairs is None: return same_fam[a, b]
    return (LABELS[a], LABELS[b]) in pairs or (LABELS[b], LABELS[a]) in pairs
def tiebreak(Sx, Qx, pred, margin, w, pairs):
    out = pred.copy(); n = 0
    for i in range(len(pred)):
        a = pred[i]; s = Sx[i].copy(); s[a] = -np.inf; b = int(s.argmax())
        if not pair_ok(a, b, pairs) or Sx[i, a] - Sx[i, b] > margin: continue
        za = Sx[i, a] + w * Qx[i, a]; zb = Sx[i, b] + w * Qx[i, b]
        if zb > za: out[i] = b; n += 1
    return out, n
GRP = np.zeros(len(tr), int)
for f in range(5): b = folds == f; GRP[b] = recover_groups(tr.text.values[b], 0.90) + 1000 * f
base_pred = S.argmax(1); pa = np.zeros(len(y), int)
for f in range(5): b = folds == f; pa[b] = assign(S[b], GRP[b])
print(f'stack argmax {bacc(y, base_pred):.4f} | stack+assign {bacc(y, pa):.4f}')
grid = list(itertools.product([0.25, 0.5, 1.0, 2.0, 3.0], [0.5, 1.0, 2.0, 4.0]))
for start_name, start in [('argmax', base_pred), ('assign', pa)]:
    for pname, pairs in PAIRS.items():
        pred = start.copy(); ch = []; nch = 0
        for f in range(5):
            a, b = folds != f, folds == f
            best = max(grid, key=lambda mw: bacc(y[a], tiebreak(S[a], Q[a], start[a], mw[0], mw[1], pairs)[0]))
            pred[b], n = tiebreak(S[b], Q[b], start[b], best[0], best[1], pairs); ch.append(best); nch += n
        print(f'  start={start_name:6s} pairs={pname:18s} nested BA={bacc(y, pred):.4f} (Δ{bacc(y, pred)-bacc(y, start):+.4f}) rows changed={nch} chosen(margin,w)={ch}')
# fixed-setting curve for the most promising (all siblings, argmax start) so we see how flat it is
print('fixed settings, all siblings, argmax start:')
for m in [0.5, 1.0, 2.0]:
    print('  margin', m, ' '.join(f'w={w}:{bacc(y, tiebreak(S, Q, base_pred, m, w, None)[0]):.4f}' for w in [0.5, 1, 2, 4]))
