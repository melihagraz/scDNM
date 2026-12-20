import common  # noqa: F401  (sets sys.path / data paths)
import sys, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from common import load, preprocess
from scdnm_v2 import ScDNM2, ScDNM3, make_mask, Bagged
ds=sys.argv[1]; adata,y=load(ds)
tr,_=next(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
dtr,dva=train_test_split(tr,test_size=0.25,stratify=y[tr],random_state=99)
for NG in (500,2000):
    Xt,Xv,_=preprocess(adata,dtr,dva,NG); yt,yv=y[dtr],y[dva]
    for K in (4,8):
      for l2g in (0.03,0.1,0.3):
        for cls in (ScDNM2,ScDNM3):
            m=cls(make_mask("random",Xt,yt,K,seed=1),l2_global=l2g,l2_dend=1e-2,seed=1).fit(Xt,yt)
            p=m.predict_proba(Xv)
            print(NG,K,l2g,cls.__name__,f"acc={accuracy_score(yv,p>=.5):.4f} auc={roc_auc_score(yv,p):.4f} share={m.dendrite_share(Xv):.3f} lg={m.loss_global_:.4f} lj={m.loss_joint_:.4f}",flush=True)
