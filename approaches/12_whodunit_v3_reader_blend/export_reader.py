# Fit the final Whodunit reader on all of train (features centred by true prompt groups) and export compact weights.
import sys, json, zlib, base64, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, 'src'); from common import LABELS
tr = pd.read_csv('data/train.csv'); y = np.searchsorted(LABELS, tr.model.values); g = tr.prompt_id.values
F = np.concatenate([np.load(f'feats/{t}.npy').reshape(len(tr), -1) for t in ['q06', 'q17']], 1)
Fc = F.copy()
for p in np.unique(g):
    m = g == p; Fc[m] -= Fc[m].mean(0)
sc = StandardScaler().fit(Fc); clf = LogisticRegression(C=0.05, max_iter=5000, class_weight='balanced').fit(sc.transform(Fc), y)
assert list(clf.classes_) == list(range(18))
# fold the scaler into the linear layer: z = ((x - mu)/sd) @ W.T + b  ==  x @ (W/sd).T + (b - (W/sd) @ mu)
W = clf.coef_ / sc.scale_[None, :]; b = clf.intercept_ - W @ sc.mean_
blob = base64.b64encode(zlib.compress(np.concatenate([W.ravel(), b]).astype(np.float32).tobytes(), 9)).decode()
json.dump({'labels': LABELS, 'dim': int(W.shape[1]), 'readers': ['0.6b-base', '1.7b-base'], 'fractions': [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0], 'blob': blob},
          open('kaggle/v3/whodunit_reader_weights.json', 'w'))
# self-check: decoded weights reproduce sklearn's decision function
raw = np.frombuffer(zlib.decompress(base64.b64decode(blob)), np.float32); W2 = raw[:-18].reshape(18, -1); b2 = raw[-18:]
print('dim', W.shape, 'blob chars', len(blob), 'max abs diff', np.abs((Fc[:50] @ W2.T + b2) - clf.decision_function(sc.transform(Fc[:50]))).max())
print('train BA (in-sample, sanity only):', np.mean([np.mean(clf.predict(sc.transform(Fc))[y == k] == k) for k in range(18)]).round(3))
