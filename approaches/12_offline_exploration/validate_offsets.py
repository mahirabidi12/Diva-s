"""Per-class log-prob offsets tuned for balanced accuracy, chosen on 4 folds, scored on the 5th.
Coordinate ascent on 18 offsets; evaluated on full data and on uneven-count subsamples
(class keep rates 0.3-1.0), since the hidden test's class mix differs from train."""
from harness import *

def fit_offsets(lp, y, steps=np.linspace(-1, 1, 21), rounds=3):
    b = np.zeros(18)
    for _ in range(rounds):
        for c in range(18):
            best = (ba(y, (lp + b).argmax(1)), b[c])
            for s in steps:
                bb = b.copy(); bb[c] = s
                v = ba(y, (lp + bb).argmax(1))
                if v > best[0] + 1e-9: best = (v, s)
            b[c] = best[1]
    return b

def cv(mask):
    idx = np.flatnonzero(mask); y = Y[idx]; lp = LP[idx]; f = F[idx]
    pred = np.empty(len(idx), int)
    for k in range(5):
        tr, te = f != k, f == k
        b = fit_offsets(lp[tr], y[tr])
        pred[te] = (lp[te] + b).argmax(1)
    return ba(y, lp.argmax(1)), ba(y, pred)

rng = np.random.default_rng(7)
masks = [np.ones(len(Y), bool)]
for s in range(4):
    rate = rng.uniform(0.3, 1.0, 18)
    masks.append(rng.random(len(Y)) < rate[Y])
for m in masks:
    b0, b1 = cv(m); print('n=%d base %.4f offsets(cv) %.4f delta %+.4f' % (m.sum(), b0, b1, b1 - b0), flush=True)
