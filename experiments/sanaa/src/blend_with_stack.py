# Does our frozen-Qwen reader add signal on top of the public 0.758 stack? Same prompt-grouped folds; blend weight fit inside training folds only.
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import log_softmax
sys.path.insert(0, 'src'); from common import LABELS, recover_groups, assign, bacc
z = np.load('data/oof/stack_oof.npz'); tr = pd.read_csv('data/train.csv'); assert (z['ids'] == tr.id.values).all() and list(z['labels']) == LABELS
S = z['lp'].astype(np.float64); y = z['y']; folds = z['folds']; g = tr.prompt_id.values
F = np.concatenate([np.load(f'feats/{t}.npy').reshape(len(tr), -1) for t in ['q06', 'q17']], 1)
def center_by(X, grp):
    X = X.copy()
    for c in np.unique(grp):
        m = grp == c
        if m.sum() >= 2: X[m] -= X[m].mean(0)
    return X
Q = np.zeros_like(S); grp_all = np.zeros(len(tr), int)
for f in range(5):
    a, b = folds != f, folds == f
    grp = recover_groups(tr.text.values[b], 0.90); grp_all[b] = grp + 1000 * f
    Xa = center_by(F[a], g[a]); sc = StandardScaler().fit(Xa)
    clf = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(sc.transform(Xa), y[a])
    Q[b] = log_softmax(clf.decision_function(sc.transform(center_by(F[b], grp))), 1)
print(f'stack alone           BA={bacc(y, S.argmax(1)):.4f}')
print(f'our reader alone      BA={bacc(y, Q.argmax(1)):.4f}')
# nested: choose w on the other folds' OOF, apply to the held-out fold
ws = np.round(np.arange(0, 0.61, 0.05), 2); pred = np.zeros(len(y), int); chosen = []
for f in range(5):
    a, b = folds != f, folds == f
    best = max(ws, key=lambda w: bacc(y[a], (S[a] + w * Q[a]).argmax(1))); chosen.append(best)
    pred[b] = (S[b] + best * Q[b]).argmax(1)
print(f'nested blend          BA={bacc(y, pred):.4f}  (w per fold: {chosen})')
for w in [0.1, 0.2, 0.3, 0.5]: print(f'  fixed w={w:.1f}          BA={bacc(y, (S + w * Q).argmax(1)):.4f}')
