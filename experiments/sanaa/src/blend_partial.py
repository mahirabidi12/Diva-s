# Realistic check: partial prompt groups (2-18 models per prompt), stack vs stack+our reader, with and without group assignment.
import sys, numpy as np, pandas as pd
from scipy.special import log_softmax
sys.path.insert(0, 'src'); from common import recover_groups, assign, bacc
z = np.load('data/oof/stack_oof.npz'); tr = pd.read_csv('data/train.csv'); S = z['lp'].astype(float); y = z['y']; folds = z['folds']; g = tr.prompt_id.values
C = np.load('feats/oof_cands.npz'); rng = np.random.default_rng(1)
for qn in ['q06pq17_centered', 'q06pq17_centered_C0.02']:
    Q = C[qn]
    for scen, lo, hi in [('random 2-18', 2, 19), ('small 2-6', 2, 7), ('large 10-18', 10, 19)]:
        res = {}
        for rep in range(4):
            keep = []
            for p in np.unique(g):
                ix = np.where(g == p)[0]; keep += list(rng.choice(ix, min(int(rng.integers(lo, hi)), len(ix)), replace=False))
            k = np.array(sorted(keep))
            for f in range(5):
                kk = k[folds[k] == f]; grp = recover_groups(tr.text.values[kk], 0.90)
                for w in [0.0, 0.1, 0.2, 0.3]:
                    Z = S[kk] + w * Q[kk]
                    res.setdefault(('argmax', w), []).append((y[kk], Z.argmax(1)))
                    res.setdefault(('assign', w), []).append((y[kk], assign(log_softmax(Z, 1), grp)))
        print(f'--- {qn} | {scen}')
        for (mode, w), parts in sorted(res.items()):
            yt = np.concatenate([p[0] for p in parts]); yp = np.concatenate([p[1] for p in parts])
            print(f'   {mode:7s} w={w:.1f}  BA={bacc(yt, yp):.4f}')
