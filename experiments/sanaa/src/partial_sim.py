import pandas as pd, numpy as np, sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from scipy.sparse import hstack
from scipy.special import log_softmax
sys.path.insert(0,'src'); from common import *
tr=pd.read_csv('data/train.csv'); y=tr.model.values; g=tr.prompt_id.values; rng=np.random.default_rng(0)
folds=[]
for a,b in GroupKFold(5).split(tr,y,g):
    vc=TfidfVectorizer(analyzer='char',ngram_range=(1,5),min_df=2,sublinear_tf=True,max_features=200000)
    vw=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    Xa=hstack([vc.fit_transform(tr.text.iloc[a]),vw.fit_transform(tr.text.iloc[a])]).tocsr(); Xb=hstack([vc.transform(tr.text.iloc[b]),vw.transform(tr.text.iloc[b])]).tocsr()
    clf=LogisticRegression(C=10,max_iter=2000,class_weight='balanced').fit(Xa,y[a]); folds.append((b,clf.decision_function(Xb)))
print('fitted',flush=True)
def run(scenario,reps=3):
    out={}
    for r in range(reps):
        for b,Z in folds:
            keep=[]
            for p in np.unique(g[b]):
                ix=np.where(g[b]==p)[0]
                k=len(ix) if scenario=='full18' else rng.integers(2,7) if scenario=='small 2-6' else rng.integers(2,19)
                keep+=list(rng.choice(ix,min(k,len(ix)),replace=False))
            keep=np.array(sorted(keep)); Zk=Z[keep]; yt=np.searchsorted(LABELS,y[b][keep]); texts=tr.text.values[b][keep]
            L=log_softmax(Zk,1); out.setdefault('raw',[]).append(bacc(yt,Zk.argmax(1)))
            for th in [0.80,0.85,0.90]:
                grp=recover_groups(texts,th)
                out.setdefault(f'assign th={th}',[]).append(bacc(yt,assign(L,grp)))
                out.setdefault(f'center+assign th={th}',[]).append(bacc(yt,postprocess(Zk,grp)))
    print(f'--- {scenario}'); [print(f'  {k:24s} {np.mean(v):.3f}') for k,v in out.items()]
# (scenario sweep done above)

from sklearn.cluster import AgglomerativeClustering
def mahir_groups(texts):
    k=max(1,round(len(texts)/18)); v=TfidfVectorizer(max_features=5000,stop_words='english'); X=v.fit_transform(texts)
    D=np.clip(1-(X@X.T).toarray(),0,None); np.fill_diagonal(D,0)
    return AgglomerativeClustering(n_clusters=k,metric='precomputed',linkage='average').fit_predict(D)
print('--- head-to-head: forced n/18 clusters (Mahir) vs threshold 0.90 (ours), assignment only')
for scen,lo,hi in [('full18',18,19),('random 2-18',2,19),('small 2-6',2,7)]:
    rm,ro,rr=[],[],[]
    for r in range(3):
        for b,Z in folds:
            keep=[]
            for p in np.unique(g[b]):
                ix=np.where(g[b]==p)[0]; keep+=list(rng.choice(ix,min(int(rng.integers(lo,hi)),len(ix)),replace=False))
            keep=np.array(sorted(keep)); L=log_softmax(Z[keep],1); yt=np.searchsorted(LABELS,y[b][keep]); t=tr.text.values[b][keep]
            rr.append(bacc(yt,L.argmax(1))); rm.append(bacc(yt,assign(L,mahir_groups(t)))); ro.append(bacc(yt,assign(L,recover_groups(t,0.90))))
    print(f'  {scen:12s} raw={np.mean(rr):.3f}  forced-n/18={np.mean(rm):.3f}  threshold={np.mean(ro):.3f}')
