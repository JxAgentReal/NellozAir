from pathlib import Path
import os,json,joblib,sys,time
os.environ['OMP_NUM_THREADS']='3'
os.environ['OPENBLAS_NUM_THREADS']='1'
from rest import *
from sklearn.ensemble import HistGradientBoostingClassifier
dest=Path(__file__).resolve().parent
src=dest.parent/'focus220'
p=dict(np.load(src/'personal.npz'))
splits=json.load(open(src/'ppl/splits.json'))
starts=np.r_[0,np.cumsum(p['lens'])]
lookup={k:np.arange(starts[i],starts[i+1]) for i,k in enumerate(p['ids'])}
x=features(p['long'],p['short'])
assert np.isfinite(x).all()
def fit(tag):
    start=time.monotonic()
    sp=splits[tag]
    tr=np.concatenate([lookup[k] for k in sp['train']])
    te=np.concatenate([lookup[k] for k in sp['test']])
    tr=tr[(p['y'][tr]>=0)&p['valid'][tr]]
    assert not np.intersect1d(tr,te).size
    y=p['y'][tr]
    day=p['day'][tr]
    # Balance different motion classes as well as natural activity and pauses.
    z=np.where(day,14,y)
    mass=np.r_[np.full(13,.50/13),.18,.32]
    wt=mass[z]/np.bincount(z)[z]
    classifier=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=19,max_depth=6,min_samples_leaf=65,
        learning_rate=.080,l2_regularization=1.5,max_bins=128,early_stopping=False,random_state=230)
    classifier.fit(x[tr],y!=13,sample_weight=wt*len(tr))
    pred=classifier.predict_proba(x[te])[:,1]
    forest=[v[0].nodes for v in classifier._predictors]
    nodes=np.zeros((len(forest),max(map(len,forest))),dtype=forest[0].dtype)
    for i,tree in enumerate(forest):nodes[i,:len(tree)]=tree
    model=(nodes,float(classifier._baseline_prediction[0,0]),1)
    idx=np.arange(len(te))[::25]
    assert np.allclose(pred[idx],[fast_predict(model,r) for r in x[te[idx]]],rtol=0,atol=1.e-10)
    if tag=='current':
        joblib.dump(model,dest/'rest.joblib')
        joblib.dump(classifier,dest/'rest-sklearn.joblib')
    np.save(dest/(tag+'-rest.npy'),pred)
    a=np.load(dest/(tag+'.npz'))
    assert np.array_equal(a['y'],p['y'][te])
    print(tag,len(tr),len(te),time.monotonic()-start,flush=True)
for t in sys.argv[1:]:fit(t)
