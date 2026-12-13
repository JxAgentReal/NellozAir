"""Paired segment bootstrap within the two known sessions, preserving every matched decision.
No window is considered an independent person, session or trial."""
from pathlib import Path
import numpy as np,json
out=Path(__file__).resolve().parent
r=json.loads((out/'transfer.json').read_text())
f=dict(np.load(out/'transfer-scores.npz'))
r['refit']=json.loads((out/'motion/transfer-final.json').read_text())
q=np.load(out/'motion/transfer-calibrated.npz')
assert np.array_equal(q['labels'],f['y']) and np.array_equal(q['day'],f['day'])
f['refit']=q['calibrated']
keys,ix=np.unique(f['runs'],return_inverse=True)
docs={Path(d['name']).stem:d['session'] for d in json.loads((out.parent/'round100/manifest.json').read_text())['documents']}
session=np.array([docs.get(k.rsplit('-',1)[0],k.rsplit('-',1)[0]) for k in keys])
groups=[np.flatnonzero((session==s)&np.isin(keys,np.unique(f['runs'][~f['day']]))) for s in np.unique(session)]
assert len(groups)==2
idx=np.concatenate(groups)
rng=np.random.default_rng(20261213)
sample=np.column_stack([rng.choice(g,size=(10000,len(g)),replace=True) for g in groups])
names=list(r['prior']['per_class'])
focused=[5,6,8,11,12]
masks={'all':list(range(13)), 'focus5':focused, **{k:[i] for i,k in enumerate(names)}}
def stats(name,classes):
    scores=f[name]
    rows=np.zeros((len(keys),6))
    for e in r[name]['events']:
        if e.get('everyday'):continue
        row=rows[np.searchsorted(keys,e['run'])]
        if e['actual'] in classes:
            row[0]+=e['actual']==e['predicted']
            row[1]+=1
        if e['predicted'] in classes and e['predicted']!=e['actual']:row[2]+=1
    mask=np.isin(f['y'],classes)&~f['day']
    for i,w in enumerate([np.ones(mask.sum()),-np.log(scores[mask,f['y'][mask]]),scores[mask].argmax(1)==f['y'][mask]]):
        rows[:,3+i]=np.bincount(ix[mask],w,minlength=len(keys))
    return rows
def metrics(a):
    hit,total,fp,n,nll,c=a.T
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.stack([hit/total,c/n,np.exp(nll/n),2*hit/(hit+total+fp)],axis=-1)
def as_dict(v):return dict(zip(['hit_rate','window_accuracy','PPL','event_F1'],v))
ans={}
for k,cl in masks.items():
    a,b=[stats(j,cl) for j in ('prior','refit')]
    assert np.array_equal(a[:,[1,3]],b[:,[1,3]])
    delta=metrics(b[sample].sum(1))-metrics(a[sample].sum(1))
    item=dict(prior=as_dict(metrics(a.sum(0))),refit=as_dict(metrics(b.sum(0))),total=int(a[:,1].sum()),paired95_delta=as_dict(np.nanpercentile(delta,[2.5,97.5],axis=0).T.tolist()))
    if k=='all':
        for name in ['prior','refit']:
            for field,field2 in [('PPL','PPL'),('hit_rate','recall'),('event_F1','gesture_F1'),('window_accuracy','window_accuracy')]:
                assert abs(item[name][field]-r[name][field2])<1e-8
    if k in ('all','focus5'):
        print(k,item,flush=True)
    ans[k]=item
answer=dict(repetitions=10000,seed=20261213,unit='Resample whole gesture recording segments in pairs within two fixed evaluation sessions. Not a new-day generalization estimate. No everyday segment included.',groups=[len(g) for g in groups],metrics=ans)
(out/'motion/paired.json').write_text(json.dumps(answer,indent=2,allow_nan=False))
