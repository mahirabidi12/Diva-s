# Whodunit v1: n-gram classifier + threshold-based prompt-group recovery (no forced group size) + at-most-one-model-per-prompt assignment
# Centering is OFF: the hidden test likely has partial prompt groups, where centering hurts (see src/partial_sim.py).
# Team: Mahir Abidi, Sanaa Ara, Chhavi, Aanvi Solanki
import numpy as np, pandas as pd, glob, os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import AgglomerativeClustering
from scipy.sparse import hstack
from scipy.optimize import linear_sum_assignment
from scipy.special import log_softmax

def find(name):
    hits = glob.glob(f'/kaggle/input/**/{name}', recursive=True) or glob.glob(f'data/{name}')
    return hits[0]
train = pd.read_csv(find('train.csv')); test = pd.read_csv(find('test.csv'))
print('train', train.shape, 'test', test.shape)

# 1) passage classifier: character 1-5 grams + word/punctuation 1-2 grams
vc = TfidfVectorizer(analyzer='char', ngram_range=(1, 5), min_df=2, sublinear_tf=True, max_features=200000)
vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]")
Xtr = hstack([vc.fit_transform(train.text), vw.fit_transform(train.text)]).tocsr()
Xte = hstack([vc.transform(test.text), vw.transform(test.text)]).tocsr()
clf = LogisticRegression(C=10, max_iter=2000, class_weight='balanced').fit(Xtr, train.model)
Z = clf.decision_function(Xte)

# 2) recover prompt groups in test (no prompt_id): cluster on content words
def recover_groups(texts, th=0.90):
    if len(texts) < 4: return np.arange(len(texts))
    v = TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=2, token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b')
    X = v.fit_transform(texts); D = np.clip(1 - (X @ X.T).toarray(), 0, None); np.fill_diagonal(D, 0)
    return AgglomerativeClustering(n_clusters=None, distance_threshold=th, metric='precomputed', linkage='average').fit_predict(D)
grp = recover_groups(test.text.values)
print('recovered groups:', grp.max() + 1)

# 3) each model answers a prompt at most once: assignment within each group
L = log_softmax(Z, axis=1); pred = L.argmax(1)
for c in np.unique(grp):
    ix = np.where(grp == c)[0]
    if len(ix) < 2: continue
    r, cc = linear_sum_assignment(-L[ix]); pred[ix[r]] = cc

sub = pd.DataFrame({'id': test['id'], 'model': clf.classes_[pred]})
assert sub.id.is_unique and sub.model.isin(clf.classes_).all() and len(sub) == len(test)
sub.to_parquet('submission.parquet', index=False)
print(sub.head()); print(sub.model.value_counts())
