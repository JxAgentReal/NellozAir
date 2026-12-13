"""Paired retrospective data ablation. A and B have been used for selection. Not blind."""
from evaluate69 import *
from collections import defaultdict
def pairs(ds,train_ds,added,tag,before):
    result={}; ref=Frozen()
    assert not {d[1] for d in ds}&{d[1] for d in train_ds+added}
    policy=json.load(open(out/'locked.json'))
    cfg=policy['config']; n=sum(len(d[4]) for d in train_ds)
    result['training_counts']=[n,n+sum(len(d[4]) for d in added)]
    result['before_keys']=[d[1] for d in train_ds]; result['added_keys']=[d[1] for d in added];result['query_keys']=[d[1] for d in ds]
    result['steps']={}
    for step in ['without','with']:
        if step=='without':
            assert np.array_equal(before['y'],supervision(ds))
            tab={'base':before['base'],'candidate':combine(before,cfg)}
        else:
            tr=train_ds+added
            model=dict(base=trainbase(tr),models={k:train_variant(k,tr) for k in cfg['weights'] if k!='base'},config=cfg)
            tab=predictall(model,ds)
        np.savez_compressed(out/(tag+'-'+step+'.npz'),**tab,y=supervision(ds))
        scores=result['steps'][step]={k:test(ds,tab[k],ref,supervision(ds),True) for k in ['base','candidate']}
        print(tag,step,'reference',concise(scores['base']),'fusion',concise(scores['candidate']),flush=True)
    return result
def bootstrap(r,method):
    z=defaultdict(lambda:np.zeros((2,3),float))
    for j,key in enumerate(['without','with']):
        for a in r['steps'][key][method]['events']:
            pred=a['predicted'];true=a['actual']
            is_hit=pred==true
            z[a['round']][j]+=np.array([is_hit,not is_hit and pred!=None,not is_hit and true!='everyday'])
    m=np.stack(list(z.values()))
    rng=np.random.default_rng(692)
    t=rng.integers(0,len(m),size=(4000,len(m)))
    s=m[t].sum(1)
    f=2*s[:,:,0]/(2*s[:,:,0]+s[:,:,1]+s[:,:,2])
    return np.percentile(f[:,1]-f[:,0],[2.5,50,97.5]).tolist()
if __name__=='__main__':
    newds=loadnew()
    results={'interpretation':'paired retrospective historical development replays, same policy per pair. Percentiles resample rounds within each session, not new subjects.'}
    for tag,tr,query in [('A',old,A),('B',old+A,B)]:
        rr=results[tag]=pairs(query,tr,newds,tag,dict(np.load(out/(tag+'.npz'))))
        rr['paired_delta_p025_50_975']={k:bootstrap(rr,k) for k in ['base','candidate']}
        (out/'data-value.json').write_text(json.dumps(results,indent=2))
    # Small prospective-style test: add only ten examples from the earlier session, hold out the later one.
    docs=json.load(open(out/'quality.json'))['documents']
    first={a['run'] for a in docs if a['session']==docs[0]['session']}
    part1=[d for d in newds if d[1].split('-')[0] in first]
    part2=[d for d in newds if d[1].split('-')[0] not in first]
    assert sum(len(d[4]) for d in part1)==10 and sum(len(d[4]) for d in part2)==54
    p=np.load(out/'predictions.npz')
    ix=np.isin(p['key'],[d[1] for d in part2])
    results['later_session']=pairs(part2,old+A+B,part1,'later_session',{k:p[k][ix] for k in p.files})
    (out/'data-value.json').write_text(json.dumps(results,indent=2))
