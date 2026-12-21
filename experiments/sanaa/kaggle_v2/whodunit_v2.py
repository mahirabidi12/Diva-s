# Whodunit v2 (team: Mahir Abidi, Sanaa Ara, Chhavi, Aanvi Solanki)
# Frozen Qwen3 base model as a "style reader": mean-pooled hidden states from 7 layers -> per-prompt centering
# (removes the shared topic) -> logistic regression -> threshold-based prompt-group recovery -> at-most-one-model-per-prompt assignment.
# Local prompt-grouped CV (Qwen3-0.6B + 1.7B): 0.621 with full prompt groups, 0.563 with partial groups (2-18 models), vs 0.45 for TF-IDF.
import glob, os, time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from scipy.optimize import linear_sum_assignment
from scipy.special import log_softmax

ROOT = os.environ.get('INPUT_ROOT', '/kaggle/input')
def find(name):
    hits = glob.glob(f'{ROOT}/**/{name}', recursive=True)
    return hits[0]
train = pd.read_csv(find('train.csv')); test = pd.read_csv(find('test.csv'))
# every attached Qwen base model is used as a reader; features are concatenated (CV: 0.6B+1.7B beats either alone)
MODEL_DIRS = sorted({os.path.dirname(c) for c in glob.glob(f'{ROOT}/**/config.json', recursive=True) if os.path.exists(os.path.join(os.path.dirname(c), 'tokenizer.json'))})
print('train', train.shape, 'test', test.shape, 'readers', MODEL_DIRS, flush=True)

# 1) style features from frozen base LLMs: mean-pooled hidden states from 7 layers each
def embed(model, tok, layers, texts, bs=8):
    order = np.argsort([len(t) for t in texts]); out = np.zeros((len(texts), len(layers), model.config.hidden_size), np.float32)
    with torch.inference_mode():
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            enc = tok([texts[j] for j in idx], return_tensors='pt', padding=True, truncation=True, max_length=512).to(model.device)
            hs = model(**enc, output_hidden_states=True).hidden_states; m = enc['attention_mask'].unsqueeze(-1).float()
            for k, l in enumerate(layers):
                h = hs[l].float(); mm = m.to(h.device); out[idx, k] = ((h * mm).sum(1) / mm.sum(1)).cpu().numpy()
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape(len(texts), -1)
t0 = time.time(); Ftr, Fte = [], []
for d in MODEL_DIRS:
    tok = AutoTokenizer.from_pretrained(d); model = AutoModel.from_pretrained(d, dtype=torch.float16, device_map='auto').eval()
    L = model.config.num_hidden_layers; layers = sorted(set(int(round(L * f)) for f in [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]))
    Ftr.append(embed(model, tok, layers, train.text.tolist())); Fte.append(embed(model, tok, layers, test.text.tolist()))
    print(f'{d}: {Ftr[-1].shape[1]} features, {time.time()-t0:.0f}s', flush=True)
    del model; torch.cuda.empty_cache()
Ftr = np.concatenate(Ftr, 1); Fte = np.concatenate(Fte, 1)

# 2) recover prompt groups in test by content similarity (distance threshold, no forced group size)
def recover_groups(texts, th=0.90):
    if len(texts) < 4: return np.arange(len(texts))
    v = TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=2, token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b')
    X = v.fit_transform(texts); D = np.clip(1 - (X @ X.T).toarray(), 0, None); np.fill_diagonal(D, 0)
    return AgglomerativeClustering(n_clusters=None, distance_threshold=th, metric='precomputed', linkage='average').fit_predict(D)
def center_by(X, grp):
    X = X.copy()
    for c in np.unique(grp):
        m = grp == c
        if m.sum() >= 2: X[m] -= X[m].mean(0)
    return X
grp = recover_groups(test.text.values); sizes = np.bincount(grp)
print('test groups:', len(sizes), 'size histogram:', np.bincount(sizes)[1:].tolist(), flush=True)

# 3) classifiers: centered (topic removed) for rows in groups of >=2, raw model as fallback for singletons
y = train.model.values
sr = StandardScaler().fit(Ftr); raw_clf = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(sr.transform(Ftr), y)
Ftr_c = center_by(Ftr, train.prompt_id.values)
sc = StandardScaler().fit(Ftr_c); cen_clf = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(sc.transform(Ftr_c), y)
assert list(raw_clf.classes_) == list(cen_clf.classes_)
Z = cen_clf.decision_function(sc.transform(center_by(Fte, grp)))
single = sizes[grp] < 2
if single.any(): Z[single] = raw_clf.decision_function(sr.transform(Fte[single]))

# 4) each model answers a prompt at most once: assignment within each recovered group
Lp = log_softmax(Z, axis=1); pred = Lp.argmax(1)
for c in np.unique(grp):
    ix = np.where(grp == c)[0]
    if len(ix) < 2: continue
    r, cc = linear_sum_assignment(-Lp[ix]); pred[ix[r]] = cc

sub = pd.DataFrame({'id': test['id'], 'model': cen_clf.classes_[pred]})
assert sub.id.is_unique and len(sub) == len(test) and sub.model.notna().all()
sub.to_parquet('submission.parquet', index=False)
print(sub.model.value_counts().to_string()); print(f'done {time.time()-t0:.0f}s')
