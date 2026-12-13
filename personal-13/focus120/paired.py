"""Paired sensitivity to recording selection, conditional on just two historical test sessions."""
import json,sys,numpy as np
from pathlib import Path
out=Path(__file__).resolve().parent
r=json.loads((out/'transfer.json').read_text())
p=np.load(out/'transfer-scores.npz')
keys=np.unique(p['runs'][~p['day']])
docs={Path(d['name']).stem:d['session'] for d in json.loads((out.parent/'round100/manifest.json').read_text())['documents']}
session=np.array([docs[k.rsplit('-',1)[0]] for k in keys])
rng=np.random.default_rng(20261213)
ids=np.concatenate([rng.choice(np.where(session==s)[0],size=(5000,sum(session==s)),replace=True) for s in np.unique(session)],axis=1)
stats={}
for name,model in r.items():
    trips=[]
    for k in keys:
        ev=[x for x in model['events'] if x['run']==k]
        hit=sum(e['actual']==e['predicted'] for e in ev)
        fp=sum(e['predicted'] is not None for e in ev)-hit
        fn=sum(e['actual']<13 for e in ev)-hit
        m=(p['runs']==k)&(p['y']>=0)&(p['y']<13)
        nll=-np.log(p[name][m,p['y'][m]]).sum()
        trips.append([hit,fp,fn,nll,int(m.sum())])
    stats[name]=np.asarray(trips)
    assert stats[name][:,0].sum()==model['TP']
def metrics(x):
    tp,fp,fn,nll,n=x.T
    return np.stack([tp/(tp+fn),2*tp/(2*tp+fn+fp),np.exp(nll/n)],axis=-1)
def summary(x):
    return dict(zip(['recall','F1','PPL'],metrics(x)))
outcomes={k:dict(pooled=summary(x.sum(0)),by_session={s:summary(x[session==s].sum(0)) for s in np.unique(session)}) for k,x in stats.items()}
for name in ['refit','calibrated']:
    dif=metrics(stats[name][ids].sum(1))-metrics(stats['prior'][ids].sum(1))
    outcomes[name]['paired_95pct_delta_vs_prior']=dict(zip(['recall','F1','PPL'],np.percentile(dif,[2.5,97.5],axis=0).T.tolist()))
outcomes['protocol']=dict(test_runs=len(keys),replicates=5000,unit='recording segment within each of two historical sessions, excludes everyday. Estimates sensitivity to runs only. Cannot estimate generalization to unseen days.')
print(json.dumps(outcomes,indent=2))
(out/'paired.json').write_text(json.dumps(outcomes,indent=2))
