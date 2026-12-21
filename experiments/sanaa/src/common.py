import re, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from scipy.optimize import linear_sum_assignment
from scipy.special import log_softmax
LABELS=['claude-fable-5','claude-opus-4-6','claude-opus-4-8','claude-opus-5','claude-sonnet-5','gemini-3.1-pro-preview','gemini-3.6-flash','gemini-3.7-flash','gemini-3.8-flash','glm-5.3','glm-5.3-flash','gpt-5.5','gpt-5.6-luna','gpt-5.6-sol','gpt-5.6-terra','gpt-6-astra','kimi-k3','qwen3.8-max']
def normalize(t):
    """Make external chat-formatted answers look like competition passages (one plain paragraph)."""
    t=re.sub(r'```.*?```',' ',t,flags=re.S)
    t=re.sub(r'^\s{0,3}#{1,6}\s*','',t,flags=re.M)          # headings
    t=re.sub(r'^\s*(?:[-*+•]|\d+[.)])\s+','',t,flags=re.M)   # bullets / numbered lists
    t=re.sub(r'(\*\*|__)(.+?)\1',r'\2',t)                    # bold
    t=re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?!\w)',r'\1',t)  # italics
    t=re.sub(r'\s*\n+\s*',' ',t); t=re.sub(r'[ \t]{2,}',' ',t)
    return t.strip()
def load_external(path='data/ext'):
    w=pd.read_parquet(f'{path}/external_short_wide.parquet')
    l=w.melt(id_vars=['id','prompt'],var_name='model',value_name='text').dropna(subset=['text'])
    l['text']=l.text.map(normalize); l=l[l.text.str.split().str.len().between(30,300)]
    l['group']='ext_'+l['id'].astype(str)
    return l.reset_index(drop=True)
def recover_groups(texts, th=0.90):
    v=TfidfVectorizer(stop_words='english',sublinear_tf=True,min_df=2,token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b')
    X=v.fit_transform(texts); D=np.clip(1-(X@X.T).toarray(),0,None); np.fill_diagonal(D,0)
    return AgglomerativeClustering(n_clusters=None,distance_threshold=th,metric='precomputed',linkage='average').fit_predict(D)
def center(Z,grp):
    Z=Z.copy()
    for c in np.unique(grp):
        m=grp==c
        if m.sum()>=4: Z[m]-=Z[m].mean(0)
    return Z
def assign(L,grp):
    pred=L.argmax(1).copy()
    for c in np.unique(grp):
        ix=np.where(grp==c)[0]
        if len(ix)<2: continue
        r,cc=linear_sum_assignment(-L[ix]); pred[ix[r]]=cc
    return pred
def postprocess(Z,grp): return assign(log_softmax(center(Z,grp),1),grp)
def bacc(yt,yp,K=18): return np.mean([np.mean(yp[yt==k]==k) for k in range(K) if (yt==k).any()])
