import common  # noqa
import sys, time, numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from common import load, preprocess
from scdnm_v4 import ScDNM4
adata,y=load("nestorowa")
tr,_=next(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
dtr,dva=train_test_split(tr,test_size=0.25,stratify=y[tr],random_state=99)
for NG in (8000,):
    Xt,Xv,_=preprocess(adata,dtr,dva,NG); yt,yv=y[dtr],y[dva]
    def ev(n,p,e=""): print(NG,f"{n:30s} acc={accuracy_score(yv,p>=.5):.4f} auc={roc_auc_score(yv,p):.4f} {e}",flush=True)
    ev("XGB d3",XGBClassifier(n_estimators=300,max_depth=3,learning_rate=.05,subsample=.8,colsample_bytree=.8,n_jobs=2,random_state=0).fit(Xt,yt).predict_proba(Xv)[:,1])
    ev("LR C=.01",LogisticRegression(C=.01,max_iter=5000).fit(Xt,yt).predict_proba(Xv)[:,1])
    t=time.time(); m=ScDNM4(mode="staged",frac=.1,seed=1).fit(Xt,yt); ev("v4 staged frac.1",m.predict_proba(Xv),f"{time.time()-t:.0f}s")
