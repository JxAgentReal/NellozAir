"""Paired comparison at equal sample budget; six disjoint 51-person cohorts; same test people."""
import os
os.environ['EPN_DIR']='epn_peak'
from direct import *
x,y,fi,files=load('epn')
hold=np.array([v['holdout'] for v in files])[fi]
test=x[hold];truth=y[hold]
pool=np.unique(fi[~hold]);rng=np.random.default_rng(77);rng.shuffle(pool)
users=np.unique(fi[hold]);assert len(users)==306
idx=[[np.flatnonzero((fi==j)&(y==k)) for k in range(6)] for j in pool]
assert all(len(a)==50 for v in idx for a in v)
runs=[];preds=[]
for i in range(6):
    for group,n in [(np.arange(51*i,51*(i+1)),48),(np.arange(306),8)]:
        ii=np.hstack([rng.choice(a,n,replace=False) for j in group for a in idx[j]])
        assert len(ii)==14688
        st=StandardScaler().fit(x[ii]);xx=st.transform(x[ii])
        model=MLPClassifier(hidden_layer_sizes=(96,48),batch_size=512,random_state=945+i,learning_rate_init=.003,alpha=.003)
        for ep in range(10):
            order=rng.permutation(len(ii))
            model.partial_fit(xx[order],y[ii[order]],classes=np.arange(6))
        pred=model.predict(st.transform(test))
        preds.append(pred)
        runs.append(dict(draw=i,persons=len(group),reps_per_class=n,n=len(ii),accuracy=float(np.mean(pred==truth)),macro_f1=f1_score(truth,pred,average='macro'),train_ids=pool[group].tolist()))
        print(i,len(group),runs[-1]['accuracy'],flush=True)
pr=np.array(preds).reshape(6,2,-1)
np.savez_compressed(here/'diversity.npz',pred=pr,test_people=fi[hold],truth=truth)
a=np.stack([(pr[:,:,fi[hold]==j]==truth[fi[hold]==j]).mean(-1) for j in users],-1)
diff=(a[:,1]-a[:,0]).mean(0)
ci=np.quantile(rng.choice(diff,(4000,len(diff)),replace=True).mean(1),[.025,.975])
report=dict(paired_heldout_users=306,runs=runs,mean_accuracy=a.mean((0,2)).tolist(),difference=float(diff.mean()),bootstrap_by_test_person_95=ci.tolist(),note="Six fixed draws, intervals conditional on trained models. Trial boundaries supplied. No raw consumer wrist data used.")
print(report['mean_accuracy'],ci)
(here/'diversity.json').write_text(json.dumps(report,indent=2))
