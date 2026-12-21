# Which of our signals add the most on top of the public 0.758 stack? All OOF on the stack's own prompt-grouped folds.
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
from scipy.special import log_softmax
sys.path.insert(0, 'src'); from common import LABELS, recover_groups, assign, bacc
z = np.load('data/oof/stack_oof.npz'); tr = pd.read_csv('data/train.csv'); S = z['lp'].astype(float); y = z['y']; folds = z['folds']; g = tr.prompt_id.values
feat = {t: np.load(f'feats/{t}.npy').reshape(len(tr), -1) for t in ['q06', 'q17']}
def center_by(X, grp):
    X = X.copy()
    for c in np.unique(grp):
        m = grp == c
        if m.sum() >= 2: X[m] -= X[m].mean(0)
    return X
GRP = np.zeros(len(tr), int)
for f in range(5):
    b = folds == f; GRP[b] = recover_groups(tr.text.values[b], 0.90) + 1000 * f
def oof_llm(F, centered=True, C=0.05):
    Q = np.zeros_like(S)
    for f in range(5):
        a, b = folds != f, folds == f
        Xa = center_by(F[a], g[a]) if centered else F[a]; Xb = center_by(F[b], GRP[b]) if centered else F[b]
        sc = StandardScaler().fit(Xa); clf = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(sc.transform(Xa), y[a])
        Q[b] = log_softmax(clf.decision_function(sc.transform(Xb)), 1)
    return Q
def oof_tfidf():
    Q = np.zeros_like(S)
    for f in range(5):
        a, b = folds != f, folds == f
        vc = TfidfVectorizer(analyzer='char', ngram_range=(1, 5), min_df=2, sublinear_tf=True, max_features=200000)
        vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
        Xa = hstack([vc.fit_transform(tr.text[a]), vw.fit_transform(tr.text[a])]).tocsr(); Xb = hstack([vc.transform(tr.text[b]), vw.transform(tr.text[b])]).tocsr()
        Q[b] = log_softmax(LogisticRegression(C=10, max_iter=2000, class_weight='balanced').fit(Xa, y[a]).decision_function(Xb), 1)
    return Q
def nested(Q, ws=np.round(np.arange(0, 0.81, 0.05), 2), post=False):
    pred = np.zeros(len(y), int); ch = []
    for f in range(5):
        a, b = folds != f, folds == f
        w = max(ws, key=lambda w: bacc(y[a], (S[a] + w * Q[a]).argmax(1))); ch.append(float(w))
        Z = S[b] + w * Q[b]; pred[b] = assign(log_softmax(Z, 1), GRP[b]) if post else Z.argmax(1)
    return bacc(y, pred), ch
base = bacc(y, S.argmax(1)); print(f'stack alone {base:.4f}')
pa = np.zeros(len(y), int)
for f in range(5): b = folds == f; pa[b] = assign(S[b], GRP[b])
print(f'stack + at-most-one assignment (recovered groups): {bacc(y, pa):.4f}')
cands = {
  'q06 centered': oof_llm(feat['q06']), 'q17 centered': oof_llm(feat['q17']),
  'q06+q17 centered': oof_llm(np.concatenate([feat['q06'], feat['q17']], 1)),
  'q06+q17 raw': oof_llm(np.concatenate([feat['q06'], feat['q17']], 1), centered=False),
  'q06+q17 centered C=0.02': oof_llm(np.concatenate([feat['q06'], feat['q17']], 1), C=0.02),
  'q06+q17 centered C=0.2': oof_llm(np.concatenate([feat['q06'], feat['q17']], 1), C=0.2),
  'tfidf': oof_tfidf(),
}
np.savez('feats/oof_cands.npz', **{k.replace(' ', '_').replace('+', 'p').replace('=', ''): v for k, v in cands.items()})
for k, Q in cands.items():
    s, ch = nested(Q); s2, _ = nested(Q, post=True)
    print(f'{k:26s} alone={bacc(y, Q.argmax(1)):.4f}  stack+it={s:.4f} (Δ{s-base:+.4f}) w={ch}  +assign={s2:.4f}')
Qc = cands['q06+q17 centered']; Qr = cands['q06+q17 raw']; Qt = cands['tfidf']
for name, Q in [('centered+raw', (Qc + Qr) / 2), ('centered+tfidf', (Qc + Qt) / 2), ('centered+raw+tfidf', (Qc + Qr + Qt) / 3)]:
    s, ch = nested(Q); print(f'{name:26s} stack+it={s:.4f} (Δ{s-base:+.4f}) w={ch}')
