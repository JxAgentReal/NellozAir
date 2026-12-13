from compare import *
def flatten(x):
    # time-averaged log-bandpower with gain-invariant spatial patterns
    spec=x[:,36:76].reshape(-1,5,8)
    channel=spec.mean(1)
    spatial=spec-spec.mean(2,keepdims=True)
    temporal=x[:,92:148]
    return np.c_[spatial.reshape(len(x),-1),channel-channel.mean(1,keepdims=True),x[:,76:84],x[:,84:92],temporal]
def fit3(ds,typ,aux,spatial):
    x=data(ds)
    y=supervision(ds)
    if spatial:x=flatten(x)
    mask=y>=0
    y=np.where(y==2,1,np.where(y==3,2,0))
    x=x[mask];y=y[mask]
    if aux:
        a=np.array([a[2] for a in extra])
        x=np.vstack([x,flatten(a) if spatial else a])
        y=np.r_[y,[{13:0,2:1,3:2}[a[1]] for a in extra]]
    if typ=='lda':
        model=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=[.5,.25,.25])
    elif typ=='tree':
        model=ExtraTreesClassifier(n_estimators=96,random_state=45,n_jobs=4,class_weight='balanced')
    else:
        norm=[Normalizer()] if typ=='norm' else []
        model=make_pipeline(StandardScaler(),*norm,LogisticRegression(alpha=.08 if norm else 15,class_weight='balanced',max_iter=450))
    return model.fit(x,y)
def event3(ds,qs,j,th,steps):
    arr=np.zeros((len(qs),14))
    arr[:,j]=qs[:,j-1]
    return test_events(ds,arr,j,th,steps)
if __name__=='__main__':
    output={};cache={}
    for typ in ['lr','norm','lda','tree']:
        for spatial in [0,1]:
            for aux in [1,0]:
                tag=typ+str(spatial)+str(aux)
                model=fit3(old,typ,aux,spatial)
                x=data(A)
                q=model.predict_proba(flatten(x) if spatial else x)
                cache[tag]=q
                output[tag]={}
                for j in [2,3]:
                    vals=[]
                    for th in [.10,.20,.30,.40,.50,.60,.70,.80,.90,.95]:
                        for step in (2,3,4,5):
                            r=event3(A,q,j,th,step)
                            r.pop('log')
                            vals.append(dict(th=th,step=step,**r))
                    output[tag][names[j]]=vals
                    best=max(vals,key=lambda a:a['F1'])
                    print(tag,names[j],*[best[k] for k in ('TP','FP','FN','th','step')])
    np.savez_compressed('shortA.npz',**cache)
    Path('shortA.json').write_text(json.dumps(output,indent=2))
