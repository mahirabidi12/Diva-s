import pandas as pd, numpy as np, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.cluster import AgglomerativeClustering
from scipy.sparse import hstack
from scipy.optimize import linear_sum_assignment
from scipy.special import log_softmax
t0=time.time(); tr=pd.read_csv('data/train.csv'); y=tr.model.values; g=tr.prompt_id.values
rng=np.random.default_rng(0)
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
def assign(L,grp):  # at-most-one passage per model per group (if group bigger than 18, extra rows get argmax)
    pred=L.argmax(1).copy()
    for c in np.unique(grp):
        ix=np.where(grp==c)[0]
        if len(ix)<2: continue
        r,cc=linear_sum_assignment(-L[ix]); pred[ix[r]]=cc
    return pred
def bacc(yt,yp,K=18): return np.mean([np.mean(yp[yt==k]==k) for k in range(K) if (yt==k).any()])
res={}
for drop in [0.0,0.25]:
  for fold,(a,b) in enumerate(GroupKFold(5).split(tr,y,g)):
    if drop: b=b[rng.random(len(b))>drop]
    vc=TfidfVectorizer(analyzer='char',ngram_range=(1,5),min_df=2,sublinear_tf=True,max_features=200000)
    vw=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,token_pattern=r"(?u)\b\w+\b|[^\w\s]")
    Xa=hstack([vc.fit_transform(tr.text.iloc[a]),vw.fit_transform(tr.text.iloc[a])]).tocsr(); Xb=hstack([vc.transform(tr.text.iloc[b]),vw.transform(tr.text.iloc[b])]).tocsr()
    clf=LogisticRegression(C=10,max_iter=2000,class_weight='balanced').fit(Xa,y[a]); C=clf.classes_; yt=np.searchsorted(C,y[b])
    Z=clf.decision_function(Xb); grp=recover_groups(tr.text.iloc[b].values); gtrue=pd.factorize(g[b])[0]
    variants={'raw':Z.argmax(1),
      'center(recovered)':center(Z,grp).argmax(1),
      'assign(recovered)':assign(log_softmax(Z,1),grp),
      'center+assign(recovered)':assign(log_softmax(center(Z,grp),1),grp),
      'center+assign(TRUE groups)':assign(log_softmax(center(Z,gtrue),1),gtrue)}
    for k,p in variants.items(): res.setdefault((drop,k),[]).append(bacc(yt,p))
    print(f"drop={drop} fold{fold} done {time.time()-t0:.0f}s",flush=True)
print()
for (d,k),v in res.items(): print(f"drop={d:.2f}  {k:28s} BA={np.mean(v):.3f} ± {np.std(v):.3f}")
