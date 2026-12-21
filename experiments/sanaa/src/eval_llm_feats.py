# Prompt-grouped CV for frozen-LLM features: raw vs per-prompt centered, + threshold grouping/assignment.
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from scipy.special import log_softmax
sys.path.insert(0, 'src'); from common import LABELS, recover_groups, assign, bacc
tag = sys.argv[1]; F = np.load(f'feats/{tag}.npy'); F = F.reshape(len(F), -1)
tr = pd.read_csv('data/train.csv'); y = np.searchsorted(LABELS, tr.model.values); g = tr.prompt_id.values
def center_by(X, grp):
    X = X.copy()
    for c in np.unique(grp):
        m = grp == c
        if m.sum() >= 2: X[m] -= X[m].mean(0)
    return X
res = {}
for a, b in GroupKFold(5).split(F, y, g):
    grp_b = recover_groups(tr.text.values[b], 0.90)
    for name, (Xa, Xb) in {'raw': (F[a], F[b]), 'centered': (center_by(F[a], g[a]), center_by(F[b], grp_b))}.items():
        sc = StandardScaler().fit(Xa); clf = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(sc.transform(Xa), y[a])
        Z = clf.decision_function(sc.transform(Xb)); L = log_softmax(Z, 1)
        res.setdefault(name, []).append(bacc(y[b], Z.argmax(1))); res.setdefault(name + '+assign', []).append(bacc(y[b], assign(L, grp_b)))
        np.save(f'feats/{tag}_oof_{name}.npy', Z) if False else None
for k, v in res.items(): print(f'{tag:6s} {k:18s} BA={np.mean(v):.3f} ± {np.std(v):.3f}')
