"""Specialist: prompted motion vs everyday only. Deliberately excludes between-cue transitions."""
from intent import *
def prior(x):
    # 250 ms EMG blocks. At start use only history that actually exists.
    # No time-since-start field or zero padding.
    a=x[:,248:296].reshape(len(x),8,6)
    b=a.mean(1)
    f=np.c_[a[:,:,0],a[:,:,1],b[:,0],b[:,1],a[:,:,0].std(1),a[:,:,1].std(1)]
    parts=[b,np.diff(b),np.ptp(a,axis=2),a.std(1),np.diff(a,axis=2).std(1),a[:,:,0],a[:,:,1],a[:,:,2:].mean(2)-a[:,:,:2].mean(2)]
    for lag in (4,8,12,16):
        # Summaries computed only when history is complete (see context_score)
        ids=np.maximum(0,np.arange(len(x))[:,None]-np.arange(lag+1))
        z=f[ids]
        parts.extend([z.mean(1),z.std(1),z.min(1),z.max(1),b.mean(1,keepdims=True)-z[:,:,16:18].mean((1,2))[:,None]])
    return np.column_stack(parts)
def features(x,u):
    y=prior(x)
    return np.c_[y,pattern(x,u)]
def fit_context(db,sp,tag):
    tr=[db[k] for k in sp['train']];te=[db[k] for k in sp['test']]
    def rows(ds):
        return np.vstack([features(d[2],d[8]) for d in ds])
    def mask(ds):return np.concatenate([np.arange(len(d[3]))>=16 for d in ds])
    lab=np.concatenate([d[9] for d in tr])
    daily=np.concatenate([d[6] for d in tr])
    ids=np.flatnonzero(mask(tr)&(lab>=0)&((lab<13)|daily))
    x=rows(tr)[ids];z=rows(te)
    y=(lab[ids]<13).astype('i4')
    group=np.concatenate([np.full(len(d[3]),i) for i,d in enumerate(tr)])[ids]
    w=.5/np.bincount(y)[y]
    hard=np.zeros(len(y))
    for j,(a,b) in enumerate(GroupKFold(3).split(x,y,group)):
        scout=fit(x[a],y[a],w[a],709+j,32)
        hard[b]=scout.predict_proba(x[b])[:,1]
    sel=y==0
    w[sel]*=1+9*hard[sel]**2
    w[sel]*=.5/w[sel].sum()
    m=fit(x,y,w,715,112)
    if tag=='current':joblib.dump(m,here/'context.joblib',compress=2)
    s=m.predict_proba(z)[:,1]
    s[~mask(te)]=1
    np.save(here/(tag+'_context.npy'),s)
    print(tag,len(ids),int(sel.sum()),flush=True)
if __name__=='__main__':
    db=joblib.load(here/'cache.joblib')
    for tag,sp in json.load(open(here/'splits.json')).items():fit_context(db,sp,tag)
