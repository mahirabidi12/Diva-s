# Whodunit reader weights: linear head trained by our team on train.csv (scaler folded in), attached as dataset sanaaara/whodunit-reader-weights
import glob as _g
_wf = _g.glob('/kaggle/input/**/whodunit_reader_weights.json', recursive=True)
WHODUNIT_WEIGHTS_JSON = open(_wf[0]).read() if _wf else '{}'
print('Whodunit weights file:', _wf[0] if _wf else 'MISSING (reader will be skipped)')

# ===== Whodunit reader (our team's contribution: Mahir Abidi, Sanaa Ara, Chhavi, Aanvi Solanki) =====
# Frozen Qwen3-0.6B + 1.7B base models read each test passage; mean-pooled hidden states from 7 layers are centred
# within recovered prompt groups (removes the shared topic, keeps style) and scored by a linear head we trained on train.csv.
# Offline check on the public stack's out-of-fold predictions (tbn12321/ntl-stack-oof): adding this reader at weight 0.2
# raised balanced accuracy in every partial-prompt-group scenario (+0.009 to +0.019). If anything fails here, the
# pipeline runs exactly as before (infer.py only uses this file if it exists and passes its checks).
import os, gc, glob, json, zlib, base64, time
import numpy as np, pandas as pd, torch
WHODUNIT_LP = '/kaggle/temp/whodunit/whodunit_lp.npz'
WHODUNIT_W = 0.20
os.environ['WHODUNIT_W'] = str(WHODUNIT_W)
try:
    _t0 = time.time()
    from transformers import AutoTokenizer, AutoModel
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import AgglomerativeClustering
    _spec = json.loads(WHODUNIT_WEIGHTS_JSON)
    _raw = np.frombuffer(zlib.decompress(base64.b64decode(_spec['blob'])), np.float32)
    _W = _raw[:-18].reshape(18, _spec['dim']); _b = _raw[-18:]
    _test = pd.read_csv(os.path.join(DATA, 'test.csv'))
    _texts = _test.text.fillna('').astype(str).tolist()

    def _find_reader(tag):
        hits = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/config.json', recursive=True)
                if tag in p.lower() and os.path.exists(os.path.join(os.path.dirname(p), 'tokenizer.json'))]
        assert hits, f'reader {tag} not attached'
        return sorted(hits, key=len)[0]

    def _embed(path, texts, bs=16):
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModel.from_pretrained(path, dtype=torch.float16).to('cuda:0').eval()
        L = model.config.num_hidden_layers
        layers = sorted(set(int(round(L * f)) for f in _spec['fractions']))
        order = np.argsort([len(t) for t in texts]); out = np.zeros((len(texts), len(layers), model.config.hidden_size), np.float32)
        with torch.inference_mode():
            for i in range(0, len(order), bs):
                idx = order[i:i + bs]
                enc = tok([texts[j] for j in idx], return_tensors='pt', padding=True, truncation=True, max_length=512).to('cuda:0')
                hs = model(**enc, output_hidden_states=True).hidden_states; m = enc['attention_mask'].unsqueeze(-1).float()
                for k, l in enumerate(layers):
                    out[idx, k] = ((hs[l].float() * m).sum(1) / m.sum(1)).cpu().numpy()
        del model; gc.collect(); torch.cuda.empty_cache()
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).reshape(len(texts), -1)

    _F = np.concatenate([_embed(_find_reader(r), _texts) for r in _spec['readers']], 1)
    assert _F.shape[1] == _spec['dim'], (_F.shape, _spec['dim'])
    # recover prompt groups by content similarity (distance threshold; group size is never forced)
    if len(_texts) >= 4:
        _v = TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=2, token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b')
        _X = _v.fit_transform(_texts); _D = np.clip(1 - (_X @ _X.T).toarray(), 0, None); np.fill_diagonal(_D, 0)
        _grp = AgglomerativeClustering(n_clusters=None, distance_threshold=0.90, metric='precomputed', linkage='average').fit_predict(_D)
    else:
        _grp = np.arange(len(_texts))
    for _c in np.unique(_grp):
        _m = _grp == _c
        if _m.sum() >= 2: _F[_m] -= _F[_m].mean(0)
    _z = _F @ _W.T + _b; _z -= _z.max(1, keepdims=True); _lp = _z - np.log(np.exp(_z).sum(1, keepdims=True))
    assert np.isfinite(_lp).all()
    os.makedirs(os.path.dirname(WHODUNIT_LP), exist_ok=True)
    np.savez(WHODUNIT_LP, ids=_test.id.astype(str).values.astype('U'), labels=np.array(_spec['labels']), lp=_lp.astype(np.float32))
    os.environ['WHODUNIT_LP'] = WHODUNIT_LP
    print(f'Whodunit reader ready: {len(_texts)} rows, {len(np.unique(_grp))} groups, {time.time()-_t0:.0f}s', flush=True)
except Exception as _e:
    os.environ.pop('WHODUNIT_LP', None)
    print('Whodunit reader SKIPPED (pipeline unchanged):', repr(_e), flush=True)
finally:
    gc.collect(); torch.cuda.empty_cache()
