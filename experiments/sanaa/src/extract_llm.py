# Mean-pooled hidden states from several layers of a frozen base LLM, used as style features.
import sys, time, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel
name = sys.argv[1]; tag = sys.argv[2]
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained(name); model = AutoModel.from_pretrained(name, torch_dtype=torch.float16).to(dev).eval()
L = model.config.num_hidden_layers; layers = sorted(set(int(round(L * f)) for f in [0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]))
print(name, 'layers', L, 'pooling', layers, flush=True)
tr = pd.read_csv('data/train.csv'); texts = tr.text.tolist()
order = np.argsort([len(t) for t in texts]); out = np.zeros((len(texts), len(layers), model.config.hidden_size), np.float32)
t0 = time.time(); bs = 8
with torch.inference_mode():
    for i in range(0, len(order), bs):
        idx = order[i:i + bs]; enc = tok([texts[j] for j in idx], return_tensors='pt', padding=True, truncation=True, max_length=512).to(dev)
        hs = model(**enc, output_hidden_states=True).hidden_states; m = enc['attention_mask'].unsqueeze(-1).float()
        for k, l in enumerate(layers):
            out[idx, k] = ((hs[l].float() * m).sum(1) / m.sum(1)).cpu().numpy()
        if i % 400 == 0: print(i, f'{time.time()-t0:.0f}s', flush=True)
np.save(f'feats/{tag}.npy', out); print('saved', out.shape, f'{time.time()-t0:.0f}s')
