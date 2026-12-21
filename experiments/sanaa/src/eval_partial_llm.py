# Robustness: centering + assignment when each held-out prompt only has a random subset of models.
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from scipy.special import log_softmax
sys.path.insert(0, 'src'); from common import LABELS, recover_groups, assign, bacc
tags = sys.argv[1].split(','); F = np.concatenate([np.load(f'feats/{t}.npy').reshape(2699, -1) for t in tags], 1)
tr = pd.read_csv('data/train.csv'); y = np.searchsorted(LABELS, tr.model.values); g = tr.prompt_id.values; rng = np.random.default_rng(0)
def center_by(X, grp, min_size=2):
    X = X.copy()
    for c in np.unique(grp):
        m = grp == c
        if m.sum() >= min_size: X[m] -= X[m].mean(0)
    return X
models = []
for a, b in GroupKFold(5).split(F, y, g):
    Xa_raw = F[a]; Xa_c = center_by(F[a], g[a])
    sr = StandardScaler().fit(Xa_raw); cr = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(sr.transform(Xa_raw), y[a])
    sc = StandardScaler().fit(Xa_c); cc = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(sc.transform(Xa_c), y[a])
    models.append((b, sr, cr, sc, cc))
for scen, lo, hi in [('full 18', 18, 19), ('random 2-18', 2, 19), ('small 2-6', 2, 7)]:
    out = {}
    for rep in range(3):
        for b, sr, cr, sc, cc in models:
            keep = []
            for p in np.unique(g[b]):
                ix = np.where(g[b] == p)[0]; keep += list(rng.choice(ix, min(int(rng.integers(lo, hi)), len(ix)), replace=False))
            k = b[np.array(sorted(keep))]; grp = recover_groups(tr.text.values[k], 0.90)
            Zr = cr.decision_function(sr.transform(F[k]))
            for ms in [2, 4, 8]:
                Zc = cc.decision_function(sc.transform(center_by(F[k], grp, ms)))
                # rows in groups too small to centre fall back to the raw model
                small = np.array([np.sum(grp == c) < ms for c in grp]); Zc[small] = Zr[small]
                out.setdefault(f'centered(min{ms})', []).append(bacc(y[k], Zc.argmax(1)))
                out.setdefault(f'centered(min{ms})+assign', []).append(bacc(y[k], assign(log_softmax(Zc, 1), grp)))
            out.setdefault('raw', []).append(bacc(y[k], Zr.argmax(1))); out.setdefault('raw+assign', []).append(bacc(y[k], assign(log_softmax(Zr, 1), grp)))
    print(f'--- {"+".join(tags)} | {scen}'); [print(f'   {n:26s} {np.mean(v):.3f}') for n, v in sorted(out.items())]
