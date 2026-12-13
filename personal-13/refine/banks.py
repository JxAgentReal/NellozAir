from learn import *
data=joblib.load('spectral_data.joblib')
def expanded(ds):
    return [(r,k,np.c_[data[k],x],*a) for r,k,x,*a in ds]
def fitbank(tr):
    x,y=transitional(expanded(tr))
    ms=[]
    for sl in [slice(0,260),slice(260,520),slice(0,520)]:
        ms.append((sl,logistic().fit(x[:,sl],y)))
    ms.append((slice(None),b.ExtraTreesClassifier(n_estimators=200,random_state=51,class_weight='balanced',n_jobs=4).fit(x,y)))
    return ms
def bank(ms,va):
    x=np.vstack([d[2] for d in expanded(va)])
    p=np.stack([m.predict_proba(x[:,s]) for s,m in ms],axis=1)
    return dict(zip([d[1] for d in va],np.split(p,np.cumsum([len(d[2]) for d in va])[:-1])))
if __name__=='__main__':
    for i,(l,h) in enumerate([(1,7),(8,14),(15,21),(22,27)]):
        tr=[d for d in dev if d[0]<22 and not l<=d[0]<=h]
        va=[d for d in dev if l<=d[0]<=h]
        np.savez('spec%d.npz'%i,**bank(fitbank(tr),va))
        print(i)
    joblib.dump(fitbank(dev),'bank.joblib',compress=2)
