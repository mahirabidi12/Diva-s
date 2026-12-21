"""Test-time self-training, simulated on train with prompt-honest cross-fitting.

Treat a draw of train rows as 'test'. Rows where the stack is confident (max p >= tau) become
pseudo-labelled; a word+char TF-IDF logistic model is fit on pseudo-labelled rows from OTHER
prompt folds only (so no topic leak from same-prompt siblings) and scores the rows of the held-out
fold. Its centred log-probs are added with weight w to rows below tau. (tau, w) are chosen on the
other folds' rows, scored on the held-out fold.
"""
import sys
from harness import *
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

TAUS = [0.8, 0.9, 0.97]; WS = [0, .1, .2, .3, .5, .75]

def run(idx):
    texts = train.text.values[idx]; lp = LP[idx]; y = Y[idx]; f = F[idx]
    conf = np.exp(lp).max(1); pl = lp.argmax(1)
    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=100000)
    vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=150000)
    X = hstack([vw.fit_transform(texts), vc.fit_transform(texts)]).tocsr()
    S = {}
    for tau in TAUS:
        s = np.zeros_like(lp)
        for k in range(5):
            src = (f != k) & (conf >= tau)
            clf = LogisticRegression(C=4, max_iter=300).fit(X[src], pl[src])
            p = np.full((int((f == k).sum()), 18), -30.0)
            p[:, clf.classes_] = clf.predict_log_proba(X[f == k])
            s[f == k] = p - p.max(1, keepdims=True)
        S[tau] = np.maximum(s, -30)
    def blend(tau, w):
        Z = lp.copy(); low = conf < tau; Z[low] += w * S[tau][low]; return Z
    pred = np.empty(len(idx), int); picks = []
    for k in range(5):
        tr, te = f != k, f == k
        tau, w = max(((t, w) for t in TAUS for w in WS), key=lambda p: ba(y[tr], blend(*p)[tr].argmax(1)))
        picks.append((tau, w)); pred[te] = blend(tau, w)[te].argmax(1)
    fixed = {(t, w): round(ba(y, blend(t, w).argmax(1)) - ba(y, lp.argmax(1)), 4) for t in TAUS for w in WS if w}
    return ba(y, lp.argmax(1)), ba(y, pred), picks, fixed

rng = np.random.default_rng(3)
draws = [np.arange(len(Y))] + [np.flatnonzero(rng.random(len(Y)) < rng.uniform(0.3, 1, 18)[Y]) for _ in range(3)]
for idx in draws:
    b0, b1, picks, fixed = run(idx)
    print(f'n={len(idx)} base {b0:.4f} selftrain(cv) {b1:.4f} ({b1-b0:+.4f}) picks {picks}', flush=True)
    print('   best fixed', sorted(fixed.items(), key=lambda kv: -kv[1])[:4], flush=True)
