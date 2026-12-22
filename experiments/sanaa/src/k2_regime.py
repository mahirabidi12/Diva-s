# Replay the sparse test regime (about 2 passages per prompt) for our reader as a final sibling tie-breaker.
import sys, itertools, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import log_softmax
sys.path.insert(0, 'src'); from common import LABELS, recover_groups, bacc
tr = pd.read_csv('data/train.csv'); st = np.load('data/oof/stack_oof.npz'); S = st['lp'].astype(float); y = st['y']; folds = st['folds']; g = tr.prompt_id.values
F = np.concatenate([np.load(f'feats/{t}.npy').reshape(len(tr), -1) for t in ['q06', 'q17']], 1)
fam = np.array([l.split('-')[0] for l in LABELS]); same_fam = fam[:, None] == fam[None, :]
def center_by(X, grp, min_size=2):
    X = X.copy()
    for c in np.unique(grp):
        m = grp == c
        if m.sum() >= min_size: X[m] -= X[m].mean(0)
    return X
heads = {}
for f in range(5):
    a = folds != f
    sr = StandardScaler().fit(F[a]); cr = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(sr.transform(F[a]), y[a])
    Fc = center_by(F[a], g[a]); sc = StandardScaler().fit(Fc); cc = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(sc.transform(Fc), y[a])
    heads[f] = (sr, cr, sc, cc); print('fold', f, 'heads fit', flush=True)
def tiebreak(Sx, Qx, pred, margin, w):
    out = pred.copy(); n = 0
    for i in range(len(pred)):
        a = pred[i]; s = Sx[i].copy(); s[a] = -np.inf; b = int(s.argmax())
        if not same_fam[a, b] or Sx[i, a] - Sx[i, b] > margin: continue
        if Sx[i, b] + w * Qx[i, b] > Sx[i, a] + w * Qx[i, a]: out[i] = b; n += 1
    return out, n
rng = np.random.default_rng(0); grid = list(itertools.product([0.25, 0.5, 1.0], [0.25, 0.5, 1.0, 2.0]))
for scen, probs in [('k~2 (1:25% 2:50% 3:25%)', [0.25, 0.5, 0.25]), ('k=2 exactly', [0, 1, 0]), ('k~4 (2-6)', None)]:
    sims = []
    for rep in range(3):
        rows = {}
        for f in range(5):
            b = np.where(folds == f)[0]; keep = []
            for p in np.unique(g[b]):
                ix = b[g[b] == p]; k = int(rng.integers(2, 7)) if probs is None else int(rng.choice([1, 2, 3], p=probs))
                keep += list(rng.choice(ix, min(k, len(ix)), replace=False))
            keep = np.array(sorted(keep)); sr, cr, sc, cc = heads[f]
            grp = recover_groups(tr.text.values[keep], 0.90); sizes = np.bincount(grp)[grp]
            Qr = log_softmax(cr.decision_function(sr.transform(F[keep])), 1)
            Qc = log_softmax(cc.decision_function(sc.transform(center_by(F[keep], grp))), 1); Qc[sizes < 2] = Qr[sizes < 2]
            rows[f] = (keep, Qr, Qc, sizes)
        sims.append(rows)
    print(f'--- {scen}')
    for qname, qi in [('raw reader', 1), ('centred reader (singletons->raw)', 2)]:
        alone = []; base = []; tb = []; nch = 0
        for rows in sims:
            pred_all = []; y_all = []; base_all = []; alone_all = []
            for f in range(5):
                keep, Qr, Qc, sizes = rows[f]; Qx = rows[f][qi]; Sx = S[keep]; p0 = Sx.argmax(1)
                # nested: choose (margin, w) on the other folds' simulated rows of this same replicate
                def score(mw):
                    yy, pp = [], []
                    for f2 in range(5):
                        if f2 == f: continue
                        k2, Qr2, Qc2, _ = rows[f2]; Q2 = rows[f2][qi]; pp.append(tiebreak(S[k2], Q2, S[k2].argmax(1), *mw)[0]); yy.append(y[k2])
                    return bacc(np.concatenate(yy), np.concatenate(pp))
                best = max(grid, key=score); p1, n = tiebreak(Sx, Qx, p0, *best); nch += n
                pred_all.append(p1); y_all.append(y[keep]); base_all.append(p0); alone_all.append(Qx.argmax(1))
            yy = np.concatenate(y_all); base.append(bacc(yy, np.concatenate(base_all))); tb.append(bacc(yy, np.concatenate(pred_all))); alone.append(bacc(yy, np.concatenate(alone_all)))
        print(f'   {qname:34s} alone={np.mean(alone):.4f}  stack={np.mean(base):.4f}  stack+tiebreak={np.mean(tb):.4f} (Δ{np.mean(tb)-np.mean(base):+.4f})  rows changed/rep={nch/3:.0f}')
