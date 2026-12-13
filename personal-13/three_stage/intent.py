"""Only causal features. No cue, round, session or application input to prediction."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np, joblib, json, hashlib, sys, time
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score
from scipy.special import expit,logit
here=Path(__file__).resolve().parent
root=here.parent
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def pattern(x,u):
    # Shape of activation on six 250 ms intervals, level and spatial selectivity.
    seq=x[:,248:296].reshape(len(x),8,6)
    a=seq.mean(1);sd=seq.std(1)
    centered=seq-a[:,None,:]
    delta=np.diff(seq,axis=2)
    return np.c_[x[:,:120],x[:,248:344],u[:,:92],a,sd,a-a[:,:1],
             np.ptp(seq,axis=2),delta.std(1),np.abs(delta).mean(1),
             np.linalg.norm(np.diff(centered,axis=2),axis=1),
             seq.max(1)-seq.min(1),np.abs(centered).max(1)]
def fit(x,y,w,seed,nt=96):
    m=ExtraTreesClassifier(n_estimators=nt,max_depth=19,min_samples_leaf=6,max_features='sqrt',random_state=seed,n_jobs=3)
    m.fit(x,y,sample_weight=w/w.mean());m.n_jobs=1
    return m
def weight(y,d):
    # Deliberate gestures, everyday, and transitions receive fixed total mass.
    a=np.where(y,0,np.where(d,1,2))
    return np.array([.50,.40,.10])[a]/np.bincount(a)[a]
def train(db,sp,tag):
    tr=[db[k] for k in sp['train']];te=[db[k] for k in sp['test']]
    X=lambda d:pattern(d[2],d[8])
    lab=np.concatenate([d[9] for d in tr])
    idx=np.flatnonzero(lab>=0)
    y=(lab[idx]<13).astype('i4')
    day=np.concatenate([d[6] for d in tr])[idx]
    group=np.concatenate([np.full(len(d[3]),i) for i,d in enumerate(tr)])[idx]
    x=np.vstack([X(d) for d in tr])[idx];ex=np.vstack([X(d) for d in te])
    env=np.vstack([d[7] for d in tr])[idx];ee=np.vstack([d[7] for d in te])
    w=weight(y,day)
    scores={}
    def save(name,m,x):
        if tag=='current':
            joblib.dump(m,here/(name+'.joblib'),compress=2)
        scores[name]=m.predict_proba(x)[:,1]
    save('own',fit(x,y,w,301),ex)
    # Mine likely false activations on held-out training sequences only.
    hard=np.zeros(len(y))
    for j,(a,b) in enumerate(GroupKFold(3).split(x,y,group)):
        scout=fit(x[a],y[a],w[a],311+j,36)
        hard[b]=scout.predict_proba(x[b])[:,1]
    w2=w.copy()
    for sel in [(y==0)&day,(y==0)&~day]:
        w2[sel]*=1+9*hard[sel]**2
        w2[sel]*=w[sel].sum()/w2[sel].sum()
    save('mined',fit(x,y,w2,301),ex)
    save('local_env',fit(env,y,w2,313,72),ee)
    pub=joblib.load(root/'round80/public.joblib')
    add=np.vstack(list(pub.values())).astype('f')
    w3=w2.copy();w3[y==0]*=.70
    wp=np.hstack([np.full(len(p),v/len(p)) for p,v in zip(pub.values(),[.025,.025,.015,.085])])
    assert list(pub)==['uci','pinch','roshambo','uji']
    save('public_env',fit(np.vstack([env,add]),np.r_[y,np.zeros(len(add),dtype='i4')],np.r_[w3,wp],313,72),ee)
    np.savez_compressed(here/(tag+'_intent.npz'),**scores,hard=hard,idx=idx,weight=w2)
    print(tag,'high-risk everyday train windows',int(((hard>.5)&day&(y==0)).sum()),'of',int(day.sum()),flush=True)
if __name__=='__main__':
    db=joblib.load(here/'cache.joblib')
    s=json.load(open(here/'splits.json'))
    for tag in sys.argv[1:] or s:train(db,s[tag],tag)
