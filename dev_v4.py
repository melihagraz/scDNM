"""Dev check on TRAINING data only (seed-42 fold-1 outer-train, 75/25 dev split)."""
import common  # noqa
import sys, time, numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier
from common import load, preprocess
from scdnm_v4 import ScDNM4
ds=sys.argv[1]; NG=int(sys.argv[2]); adata,y=load(ds)
tr,_=next(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
dtr,dva=train_test_split(tr,test_size=0.25,stratify=y[tr],random_state=99)
Xt,Xv,_=preprocess(adata,dtr,dva,NG); yt,yv=y[dtr],y[dva]
def ev(n,p,extra=""): print(f"{n:45s} acc={accuracy_score(yv,p>=.5):.4f} auc={roc_auc_score(yv,p):.4f} {extra}",flush=True)
ev("XGB d3",XGBClassifier(n_estimators=300,max_depth=3,learning_rate=.05,subsample=.8,colsample_bytree=.8,n_jobs=2,random_state=0).fit(Xt,yt).predict_proba(Xv)[:,1])
for cfg in [dict(mode='dnm'),dict(mode='staged'),dict(mode='staged',K=32,frac=.1),dict(mode='staged',n_models=10)]:
    t=time.time(); m=ScDNM4(**{'n_models':5,**cfg},seed=1).fit(Xt,yt); p=m.predict_proba(Xv)
    ev(f"v4 {cfg}",p,f"share={m.dendrite_share(Xv):.2f} {time.time()-t:.0f}s")
