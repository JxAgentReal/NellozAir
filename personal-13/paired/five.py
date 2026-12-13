"""No refitting. Select the five largest collections by recording count (stable source order)."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter
base=Path(__file__).resolve().parent
result=base/'five';result.mkdir(exist_ok=True)
sys.path.insert(0,str(base.parent/'three_stage'))
from stream import Stream, Cascade, np, softmax, spatial, short, both, pattern, features, sha, here, joblib
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=2)
files=json.load(open(base/'people_files.json'))
persons=[k for k,n in Counter(f['id'] for f in files).most_common(5)]
chosen=[f for f in files if f['id'] in persons]
assert len(set(f['sha'] for f in chosen))==len(chosen)
policies=json.load(open(here/'variants.json'))
modes=['primary','rapid','baseline']
design=dict(participants=persons,source=chosen,selection='Most available recordings per test person, tie by source manifest order',model_sha=sha(base.parent/'round100/full100.joblib'),gates={name:sha(here/name) for name in ['decision.joblib','mined.joblib','context.joblib']},policies={k:policies[k] for k in modes},gain=.20,sensitivity=[.08,.40],units='Assumed microvolts per band count, electrodes 0:16:2, 2000 to 2048 Hz. No channel fitting.',annotation='Stage-restricted kinematic proxies on common 125 ms grid. AP from ungated class ranking, skip unsupported classes. Match commands against same class in current or preceding 500 ms, one per continuous positive region. Invalid bins split regions. Not actual command intention or everyday FP.')
(result/'protocol.json').write_text(json.dumps(design,indent=2))
s=Stream('primary');m=s.model
names=s.det.p['classes'][:13]
def inference(x,u):
    probs={'base':np.mean([clf.predict_proba(x) for clf in m['base']],axis=0),
           'tree':m['models']['tree'].predict_proba(spatial((x,u),'all')),
           'lda':m['models']['lda'].predict_proba(u)}
    scores=sum(w*np.log(np.maximum(1e-5,probs[k])) for k,w in m['config']['weights'].items())
    scores[:,13]+=m['config']['bias']
    q=softmax(scores,axis=1)
    xf=x.astype('f');uf=u.astype('f')
    g=s.gate.predict_proba(pattern(xf,uf))[:,1]
    ctx=s.verifier.predict_proba(features(xf,uf))[:,1];ctx[:16]=1
    return q,g,ctx
def commands(t,q,g,ctx):
    rows={}
    for mode in modes:
        d=Cascade(s.det.p,s.det.c,policies[mode])
        labels=[d.step(at,b,lambda:v,c) for at,v,b,c in zip(t,q,g,ctx)]
        rows[mode]=np.array([k if k is not None else -1 for k in labels])
    return rows
def stats(rec):
    y=np.vstack([d['truth'][d['valid']] for d in rec]);p=np.vstack([d['prob'][d['valid'],:13] for d in rec])
    ap={k:float(average_precision_score(y[:,j],p[:,j])) if 0<y[:,j].sum()<len(y) else None for j,k in enumerate(names)}
    ok=[v for v in ap.values() if v is not None]
    counts={}
    for mode in modes:
        tp=fp=fn=0;fired=Counter();matched=Counter()
        for d in rec:
            good=d['valid'];a=d['truth'].astype(bool)&good[:,None]
            index=np.cumsum(a&~np.vstack([np.zeros((1,13),bool),a[:-1]]),axis=0)*a
            regions=int(index.max(0).sum());used=set()
            for i in np.flatnonzero(good&(d[mode]>=0)):
                k=d[mode][i];fired[names[k]]+=1
                for j in range(i,max(i-5,-1),-1):
                    if not good[j]:break
                    if index[j,k]>0 and (k,index[j,k]) not in used:
                        used.add((k,index[j,k]));matched[names[k]]+=1;break
            tp+=len(used);fn+=regions-len(used);fp+=int((good&(d[mode]>=0)).sum())-len(used)
        counts[mode]=dict(consistent=tp,unmatched=fp,missed_proxy_regions=fn,outputs=tp+fp,by_class=dict(fired),matches=dict(matched))
    return dict(records=len(rec),valid_seconds=len(y)/8,windows=len(y),support=len(ok),AP=ap,mAP=float(np.mean(ok)),prevalence={k:float(y[:,j].mean()) for j,k in enumerate(names)},counts=counts)
report={}
for gain in [.20,.08,.40]:
    recs=[]
    for f in chosen:
        path=base/'people'/(Path(f['file']).stem+'.npz')
        source=base.parents[1]/'NellozAir-FastPath/.fastpath/emg2pose-bdf'/f['file']
        assert sha(source)==f['sha']
        with np.load(path) as a:
            signal=np.clip(np.rint(a['raw']*(.20/gain)+32768),0,65535).astype('u2')
            t=a['t'];ok=a['valid'];truth=a['y']
        x=both(signal)[:,248:];u=short(signal)[8:]
        assert len(t)==len(x)==len(u)
        q,g,ctx=inference(x,u)
        d=dict(t=t,valid=ok,truth=truth,prob=q,intent=g,context=ctx,**commands(t,q,g,ctx))
        if gain==.20:
            np.savez_compressed(result/path.name,**d)
            if not recs:
                for i in (0,10,20,len(t)-1):
                    assert np.allclose(q[i],s.classify(x[:i+1],u[:i+1]),atol=1.e-6)
        recs.append(d)
    users={k:stats([d for f,d in zip(chosen,recs) if f['id']==k]) for k in persons}
    pooled=stats(recs)
    shared=[k for k in names if all(d['AP'][k] is not None for d in users.values())]
    for v in users.values():v['matched_mAP']=float(np.mean([v['AP'][k] for k in shared]))
    report[str(gain)]=dict(users=users,pooled=pooled,mean_person_mAP=float(np.mean([d['mAP'] for d in users.values()])),common=shared,matched_mean=float(np.mean([d['matched_mAP'] for d in users.values()])))
    print(gain,pooled['mAP'],pooled['valid_seconds'],[(k,round(v['mAP'],4),v['support']) for k,v in users.items()],flush=True)
    (result/'results.json').write_text(json.dumps(report,indent=2))
