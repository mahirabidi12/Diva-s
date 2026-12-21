"""Sibling specialists trained ONLY on Open Pool (prompts not near train), scored on train.csv.

For each confusable group, fit word+char TF-IDF -> SGD logistic on pool passages of that group.
On train: for rows whose stack top-1 is in the group, add w * (centred specialist log-prob) to
the group's columns. w is chosen on 4 prompt folds, scored on the 5th.
"""
import os, sys, time
from harness import *
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

GROUPS = {
    'gpt56': ['gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra'],
    'gptall': ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra'],
    'claude': ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5'],
    'glm': ['glm-5.3', 'glm-5.3-flash'],
    'flash': ['gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash'],
}
pool = pd.read_parquet(os.environ.get('NTL_POOL', 'pool_clean.parquet'))
WS = [0, .1, .2, .3, .5, .75, 1.0, 1.5]


def specialist(names, cap=25000, seed=0):
    rng = np.random.default_rng(seed)
    d = pool[pool.model.isin(names)]
    # balance the classes
    d = pd.concat([g.sample(min(len(g), cap), random_state=seed) for _, g in d.groupby('model')])
    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
    vc = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), min_df=5, max_features=300000, sublinear_tf=True)
    X = hstack([vw.fit_transform(d.text), vc.fit_transform(d.text)]).tocsr()
    clf = SGDClassifier(loss='log_loss', alpha=2e-6, max_iter=30, tol=None, random_state=seed)
    clf.fit(X, d.model)
    order = [list(clf.classes_).index(n) for n in names]
    def predict(texts):
        Z = hstack([vw.transform(texts), vc.transform(texts)]).tocsr()
        p = clf.predict_log_proba(Z)[:, order]
        return p - p.mean(1, keepdims=True)
    return predict, len(d)


if __name__ == '__main__':
    for key in sys.argv[1:] or GROUPS:
        names = GROUPS[key]; cols = [LABELS.index(n) for n in names]
        t = time.time(); pred, n = specialist(names)
        S = pred(train.text.values)
        ing = np.isin(Y, cols)
        acc_spec = np.mean(np.array(cols)[S[ing].argmax(1)] == Y[ing])
        acc_stack = np.mean(np.array(cols)[LP[ing][:, cols].argmax(1)] == Y[ing])
        gate = np.isin(LP.argmax(1), cols)
        def blended(w, rows=slice(None)):
            Z = LP.copy(); Z[np.ix_(gate, cols)] += w * S[gate]; return Z
        pred_cv = np.empty(len(Y), int); picks = []
        for f in range(5):
            tr, te = F != f, F == f
            w = max(WS, key=lambda w: ba(Y[tr], blended(w)[tr].argmax(1)))
            picks.append(w); pred_cv[te] = blended(w)[te].argmax(1)
        print(f'{key}: pool rows {n}, within-group acc specialist {acc_spec:.3f} vs stack {acc_stack:.3f}; '
              f'BA base {ba(Y, LP.argmax(1)):.4f} -> cv {ba(Y, pred_cv):.4f} ({ba(Y, pred_cv)-ba(Y, LP.argmax(1)):+.4f}) '
              f'w picks {picks}; fixed-w BA ' + ' '.join(f'{w}:{ba(Y, blended(w).argmax(1)):.4f}' for w in WS)
              + f'  [{time.time()-t:.0f}s]', flush=True)
        np.save(f'spec_{key}.npy', S)
