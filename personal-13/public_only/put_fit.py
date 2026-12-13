"""Subject-disjoint cross-validation on putEMG. All people then refitted. No private inputs."""
from direct import *
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesClassifier
def run():
    data=[];files=[]
    labels=['idle','fist','flexion','extension','index pinch','middle pinch','ring pinch','little pinch']
    markers=np.array([0,1,2,3,6,7,8,9])
    for f in sorted((here/'put').glob('*.npz')):
        pack=np.load(f)
        pid=int(f.name.split('-')[1])
        assert np.isin(pack['y'],markers).all()
        y=np.searchsorted(markers,pack['y'])
        x=pack['x']
        assert np.isfinite(x).all()
        data.append((x,y,np.full(len(y),pid)))
        files.append(dict(record=f.stem,user=pid,rate=int(pack['rate']),zip_sha256=str(pack['sha']),counts=np.bincount(y,minlength=8).tolist()))
    x,y,u=map(np.concatenate,zip(*data))
    assert len(set(u))==len(files)==44
    def fit(ix):
        key=8*u[ix]+y[ix];w=1./np.bincount(key)[key]
        model=ExtraTreesClassifier(n_estimators=144,n_jobs=3,max_depth=20,min_samples_leaf=3,random_state=232)
        model.fit(x[ix],y[ix],sample_weight=w/w.mean());model.n_jobs=1
        return model
    prob=np.zeros((len(y),8))
    testsets=[]
    for a,b in GroupKFold(5).split(x,y,u):
        assert not set(u[a]) & set(u[b])
        testsets.append(sorted(map(int,set(u[b]))))
        prob[b]=fit(a).predict_proba(x[b])
    pred=prob.argmax(1)
    assert np.allclose(prob.sum(1),1)
    r=dict(files=files,people=len(files),examples=len(y),unit='non-overlapping 360 ms windows from labeled segments',classes=labels,folds=testsets,accuracy=accuracy_score(y,pred),macro_F1=f1_score(y,pred,average='macro'),class_F1=f1_score(y,pred,average=None).tolist(),confusion=confusion_matrix(y,pred).tolist())
    print(len(y),r['accuracy'],r['macro_F1'],r['class_F1'],flush=True)
    (here/'put.json').write_text(json.dumps(r,indent=2))
    np.savez_compressed(here/'put-test.npz',prob=prob,truth=y,user=u)
    joblib.dump(dict(classes=labels,model=fit(np.arange(len(y))),people=testsets),here/'put.joblib',compress=2)
if __name__=='__main__':run()
