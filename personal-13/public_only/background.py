"""Learn motion vs negative from public features, without any personal data."""
from epn import *
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from threadpoolctl import threadpool_limits
import joblib
limits=threadpool_limits(limits=1)
aux=here.parent/'round80'
pub=joblib.load(aux/'public.joblib')
source=json.load(open(aux/'sources.json'))
files=sorted((here/'epn_gate').glob('*.npz'))
assert len(files)==612
def combine(test):
    parts=[]
    for f in files:
        if f.name.startswith('testing')!=test:continue
        with np.load(f) as a:parts.append((a['x'],a['y']>0))
    return list(map(np.concatenate,zip(*parts)))
def fit(x,y):
    # negative mass includes same-sensor rest and four complementary public sources.
    w=np.where(y,.5/y.sum(),.25/(~y).sum())
    for k,mass in [('uci',.04),('pinch',.05),('roshambo',.04),('uji',.12)]:
        n=len(pub[k])
        index=json.load(open(aux/'public'/(k+'-index.json')))
        users=np.array([v[0] for v in index]);ids,cnt=np.unique(users,return_counts=True)
        assert sorted(ids.tolist())==sorted(source['sources'][k]['subjects'])
        assert n==len(users)
        w=np.r_[w,mass/len(ids)/cnt[np.searchsorted(ids,users)]]
        x=np.vstack([x,pub[k]])
        y=np.r_[y,np.zeros(n,bool)]
    assert np.isclose(w.sum(),1)
    model=ExtraTreesClassifier(n_estimators=96,max_depth=19,min_samples_leaf=8,n_jobs=3,random_state=719)
    model.fit(x,y,sample_weight=w*len(w));model.n_jobs=1
    return model
x,y=combine(False);tx,ty=combine(True)
m=fit(x,y)
q=m.predict_proba(tx)[:,1]
report=dict(sources=source,persons={k:len(v['subjects']) for k,v in source['sources'].items()},weak_negatives=sum(len(a) for a in pub.values()),epn_trial_count=len(x)+len(tx),test_users=306,balanced_accuracy=balanced_accuracy_score(ty,q>=.5),auc=roc_auc_score(ty,q),note='EPN trial-peak rest vs motion. Other devices are auxiliary weak negatives only.')
np.savez_compressed(here/'background-test.npz',p=q,y=ty)
print(report['balanced_accuracy'],report['auc'],report['persons'],flush=True)
m=fit(np.vstack([x,tx]),np.r_[y,ty])
joblib.dump(m,here/'background.joblib',compress=2)
(here/'background.json').write_text(json.dumps(report,indent=2))
