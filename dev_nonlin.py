import common  # noqa: F401  (sets sys.path / data paths)
import sys, numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from common import load, preprocess
ds=sys.argv[1]; adata,y=load(ds)
tr,_=next(StratifiedKFold(5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
dtr,dva=train_test_split(tr,test_size=0.25,stratify=y[tr],random_state=99)
for NG in (500,2000):
    Xt,Xv,_=preprocess(adata,dtr,dva,NG); yt,yv=y[dtr],y[dva]
    mn=Xt.min(0)
    Bt=(Xt>mn+1e-6).astype(float); Bv=(Xv>mn+1e-6).astype(float)
    print(NG,"zero frac",1-Bt.mean())
    def ev(n,p): print(f"  {n:30s} acc={accuracy_score(yv,p>=.5):.4f} auc={roc_auc_score(yv,p):.4f}")
    for C in (0.003,0.01,0.03):
        ev(f"LR X C={C}",LogisticRegression(C=C,max_iter=5000).fit(Xt,yt).predict_proba(Xv)[:,1])
        ev(f"LR [X,B] C={C}",LogisticRegression(C=C,max_iter=5000).fit(np.hstack([Xt,Bt]),yt).predict_proba(np.hstack([Xv,Bv]))[:,1])
        ev(f"LR B C={C}",LogisticRegression(C=C,max_iter=5000).fit(Bt,yt).predict_proba(Bv)[:,1])
    ev("SVM",SVC(probability=True,random_state=0).fit(Xt,yt).predict_proba(Xv)[:,1])
    for d in (1,2,3):
        ev(f"XGB d{d}",XGBClassifier(n_estimators=300,max_depth=d,learning_rate=0.05,subsample=.8,colsample_bytree=.8,n_jobs=2,random_state=0).fit(Xt,yt).predict_proba(Xv)[:,1])
