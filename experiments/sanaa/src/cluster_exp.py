import pandas as pd, numpy as np, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
t=time.time(); tr=pd.read_csv('data/train.csv'); g=tr.prompt_id.values
v=TfidfVectorizer(stop_words='english',sublinear_tf=True,min_df=2,token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b')
X=v.fit_transform(tr.text); S=(X@X.T).toarray(); D=np.clip(1-S,0,None); np.fill_diagonal(D,0)
print("sim built", round(time.time()-t,1),"s")
for th in [0.80,0.85,0.88,0.90,0.92,0.95]:
    lab=AgglomerativeClustering(n_clusters=None,distance_threshold=th,metric='precomputed',linkage='average').fit_predict(D)
    sizes=np.bincount(lab); pur=sum(pd.Series(g[lab==c]).value_counts().iloc[0] for c in np.unique(lab))/len(g)
    print(f"th={th:.2f} clusters={lab.max()+1:4d} ARI={adjusted_rand_score(g,lab):.3f} purity={pur:.3f} size>18:{(sizes>18).sum()} singletons:{(sizes==1).sum()}  {time.time()-t:.0f}s",flush=True)
