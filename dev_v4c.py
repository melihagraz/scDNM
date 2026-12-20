import common  # noqa
import time, numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from common import load, preprocess
from scdnm_v4 import ScDNM4
adata,y=load("nestorowa")
tr,_=next(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
dtr,dva=train_test_split(tr,test_size=0.25,stratify=y[tr],random_state=99)
for NG in (8000,4000):
    Xt,Xv,_=preprocess(adata,dtr,dva,NG); yt,yv=y[dtr],y[dva]
    for cfg in (dict(pool=500,frac=.2),dict(pool=1000,frac=.2),dict(pool=300,frac=.3)):
        t=time.time(); m=ScDNM4(mode="staged",seed=1,**cfg).fit(Xt,yt); p=m.predict_proba(Xv)
        print(NG,cfg,f"acc={accuracy_score(yv,p>=.5):.4f} auc={roc_auc_score(yv,p):.4f} share={m.dendrite_share(Xv):.2f} {time.time()-t:.0f}s",flush=True)
