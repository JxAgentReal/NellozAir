from select69 import *
from binary import fit3
def export(tag,ds,base,policy):
    config=policy['config']
    models={k:train_variant(k,ds) for k in config['weights'] if k!='base'}
    for m in list(models.values())+base:
        if hasattr(m,'n_jobs'):m.n_jobs=1
    obj=dict(models=models,base=base,config=config,labels=names,policy=policy,
        training_keys=[d[1] for d in ds],n_prompts=sum(len(d[4]) for d in ds),aux_count=len(extra))
    dest=out/(tag+'.joblib')
    joblib.dump(obj,dest,compress=2)
    digest=sha(dest)
    (out/(tag+'.sha256')).write_text(digest)
    print(tag,obj['n_prompts'],digest,flush=True)
    return joblib.load(dest),digest
def predictall(model,ds):
    tab={'base':predictbase(model['base'],ds)}
    for k,m in model['models'].items():tab[k]=predict(m,ds,k)
    tab['candidate']=combine(tab,model['config'])
    return tab
if __name__=='__main__':
    policy=json.load(open(out/'locked.json'))
    assert policy['baseline']==SHA
    ds=loadnew();hist=old+A+B
    frozen=Frozen()
    model,digest=export('candidate69',hist,frozen.params['models'],policy)
    assert not set(model['training_keys']) & {d[1] for d in ds}
    tab=predictall(model,ds)
    y=supervision(ds)
    np.savez_compressed(out/'predictions.npz',**tab,y=y,t=np.concatenate([d[3] for d in ds]),
        valid=np.concatenate([d[5] for d in ds]),key=np.concatenate([np.repeat(d[1],len(d[3])) for d in ds]))
    result=dict(policy=policy,checkpoint=digest,protocol_hash=sha(out/'locked.json'),raw_manifest_hash=sha(out/'quality.json'),
        training_events=model['n_prompts'],auxiliary=model['aux_count'],target_count=sum(len(d[4]) for d in ds),
        labels=names,split=[dict(run=d[1],round=d[0],events=d[4],valid_ticks=int(d[5].sum())) for d in ds])
    for key in ['base','candidate']:
        x=result[key]=test(ds,tab[key],frozen,y,True)
        print(key,concise(x),x['cue_to_hit_ms'],x['per_class'],flush=True)
    (out/'results.json').write_text(json.dumps(result,indent=2))
    # Refit after writing and freezing predictions. Never score this refit on the same recordings.
    ds=hist+ds
    refit,h=export('full69',ds,trainbase(ds),policy)
    print('full refit complete')
