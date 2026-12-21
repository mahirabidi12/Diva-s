import pandas as pd, numpy as np, time, sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import GroupKFold
from scipy.sparse import hstack
sys.path.insert(0,'src'); from common import *
t0=time.time(); tr=pd.read_csv('data/train.csv'); y=tr.model.values; g=tr.prompt_id.values
ext=load_external(); print('external after normalize',len(ext),flush=True)
res={}
for fold,(a,b) in enumerate(GroupKFold(5).split(tr,y,g)):
    yt=np.searchsorted(LABELS,y[b]); grp=recover_groups(tr.text.iloc[b].values)
    for name,w_ext in [('comp only',0),('+ext w=1',1.0),('+ext w=0.3',0.3)]:
        txt=pd.concat([tr.text.iloc[a],ext.text]) if w_ext else tr.text.iloc[a]
        lab=np.concatenate([y[a],ext.model.values]) if w_ext else y[a]
        sw=np.concatenate([np.ones(len(a)),np.full(len(ext),w_ext)]) if w_ext else None
        vc=TfidfVectorizer(analyzer='char',ngram_range=(1,5),min_df=3,sublinear_tf=True,max_features=300000)
        vw=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,token_pattern=r"(?u)\b\w+\b|[^\w\s]",max_features=300000)
        Xa=hstack([vc.fit_transform(txt),vw.fit_transform(txt)]).tocsr(); Xb=hstack([vc.transform(tr.text.iloc[b]),vw.transform(tr.text.iloc[b])]).tocsr()
        clf=LinearSVC(C=0.5,class_weight='balanced').fit(Xa,lab,sample_weight=sw)
        Z=clf.decision_function(Xb)
        res.setdefault((name,'raw'),[]).append(bacc(yt,Z.argmax(1))); res.setdefault((name,'post'),[]).append(bacc(yt,postprocess(Z,grp)))
        print(f"fold{fold} {name}: raw={res[(name,'raw')][-1]:.3f} post={res[(name,'post')][-1]:.3f}  {time.time()-t0:.0f}s",flush=True)
print()
for (n,k),v in res.items(): print(f"{n:12s} {k:5s} BA={np.mean(v):.3f} ± {np.std(v):.3f}")
