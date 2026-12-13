import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json,joblib,sys
import numpy as np
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler,Normalizer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
os.chdir(Path(__file__).resolve().parent)
old=joblib.load('../refine/data.joblib')[0]
new=joblib.load('../round60/gestures.joblib')+joblib.load('../round60/daily.joblib')
A=[a for a in new if a[0]<=55]
B=[a for a in new if a[0]>55]
feat,extra=joblib.load('features.joblib')
def supervision(ds):
    ys=[]
    for r,key,x,t,e,v,d in ds:
        y=np.full(len(x),13)
        for s,k in e:
            y[(t>=s)&(t<=s+2.35)]=-1
            y[(t>=s+.68)&(t<s+1.81)]=k
        y[~v]=-1
        ys.append(y)
    return np.concatenate(ys)
def data(ds):
    return np.vstack([feat[a[1]] for a in ds])
def fit(ds,typ,aux):
    x=data(ds)
    y=supervision(ds)
    ids=np.r_[np.where((y>=0)&(y<13))[0],np.where(y==13)[0][::3]]
    x=x[ids];y=y[ids]
    if aux:
        x=np.vstack([x,np.array([a[2] for a in extra])])
        y=np.r_[y,[a[1] for a in extra]]
    if typ=='lda':
        model=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=np.ones(14)/14)
    elif typ=='tree':
        model=ExtraTreesClassifier(n_estimators=128,random_state=440,n_jobs=4,class_weight='balanced')
    else:
        norm=[Normalizer()] if typ=='norm' else []
        model=make_pipeline(StandardScaler(),*norm,LogisticRegression(alpha=.15 if norm else 25,class_weight='balanced',max_iter=450))
    return model.fit(x,y)
def baseline(ds,file):
    with np.load('../round60/'+file+'.npz') as prev:
        for _,k,x,t,*_ in ds: assert np.allclose(prev[k][:,0],t,atol=.000001,rtol=0)
        return np.vstack([prev[a[1]][:,3:] for a in ds])
if __name__=='__main__':
    out={'base':baseline(A,'old_A'),'y':supervision(A)}
    for typ in ['lr','norm','lda','tree']:
        for aux in [0,1]:
            model=fit(old,typ,aux)
            k=typ+str(aux)
            out[k]=model.predict_proba(data(A))
            print(k,np.mean(out[k].argmax(1)==out['y']),flush=True)
    np.savez_compressed('A.npz',**out)
