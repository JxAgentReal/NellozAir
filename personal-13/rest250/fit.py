"""Train an independent activity detector. No clock, session, gesture labels or prompts at inference."""
from pathlib import Path
import os,json,joblib,sys,time
os.environ['OMP_NUM_THREADS']='3'
os.environ['OPENBLAS_NUM_THREADS']='1'
out=Path(__file__).resolve().parent
src=out.parent/'adapt240'
sys.path.insert(0,str(out.parent/'command230'))
from rest import features,fast_predict,np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=3)
p=dict(np.load(src/'personal.npz'))
splits=json.load(open(src/'splits.json'))
starts=np.r_[0,np.cumsum(p['lens'])]
lookup={k:np.arange(starts[i],starts[i+1]) for i,k in enumerate(p['ids'])}
def extract(l,s):
    return features(l.astype('f'),s.astype('f'))
x=np.concatenate([extract(p['long'][i:i+4000],p['short'][i:i+4000]) for i in range(0,len(p['long']),4000)])
daily=joblib.load(out/'daily.joblib')
dx={k:extract(d[2],d[8]) for k,d in daily.items()}
def fit(tag):
    sp=splits[tag]
    tr=np.concatenate([lookup[k] for k in sp['train']])
    te=np.concatenate([lookup[k] for k in sp['test']])
    tr=tr[(p['y'][tr]>=0)&p['valid'][tr]]
    assert not np.intersect1d(tr,te).size
    y=p['y'][tr]
    day=p['day'][tr]
    ids=['first0'] if tag=='pilot' else ['first0','second0']
    train=np.concatenate([x[tr]]+[dx[k] for k in ids])
    z=np.r_[np.where(day,14,y),np.full(len(train)-len(tr),15)]
    mass=np.r_[np.full(13,.50/13),.14,.20,.16]
    wt=mass[z]/np.bincount(z)[z]
    classifier=HistGradientBoostingClassifier(max_iter=165,max_leaf_nodes=19,max_depth=6,min_samples_leaf=65,
        learning_rate=.080,l2_regularization=1.5,max_bins=128,early_stopping=False,random_state=250)
    classifier.fit(train,z<13,sample_weight=wt*len(train))
    pred=classifier.predict_proba(x[te])[:,1]
    forest=[v[0].nodes for v in classifier._predictors]
    nodes=np.zeros((len(forest),max(map(len,forest))),dtype=forest[0].dtype)
    for i,tree in enumerate(forest):nodes[i,:len(tree)]=tree
    model=(nodes,float(classifier._baseline_prediction[0,0]),1)
    held='second0' if tag=='pilot' else 'holdout0'
    unseen=classifier.predict_proba(dx[held])[:,1]
    assert np.allclose(unseen,[fast_predict(model,r) for r in dx[held]],rtol=0,atol=1.e-10)
    joblib.dump(model,out/(tag+'-activity.joblib'))
    np.savez(out/(tag+'-activity.npz'),raw=pred,y=p['y'][te],unseen=unseen)
    print(tag,np.bincount(z),np.percentile(unseen,[50,90,99]),flush=True)
for t in ('pilot','full','transfer','nodaily'):fit(t)
