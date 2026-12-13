"""Run using --references during training, --validate after it, then --test once selection is locked."""
from scaling import *
from gesture_replay_metrics import HOLD_FRAMES,intervals,count_events
def measures(tp,fp,fn,hrs):
    tp,fp,fn=map(int,(tp,fp,fn))
    return dict(TP=tp,FP=fp,FN=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                F1=2*tp/max(1,2*tp+fp+fn),false_activations_per_hour=fp/hrs)
def events(y,p,th,clock,emit=None):
    counts=np.zeros(3,'i8')
    delays=[];out={};hr=len(y)*.064/3600
    trace={}
    for j,(name,hold) in enumerate(zip(POSES,HOLD_FRAMES,strict=True)):
        t=intervals(y[:,j],clock,hold)
        a=intervals(p[:,j]>=th[j],clock,hold)
        tp,fp,fn,d=count_events(a[:,0],t,2)
        out[name]=measures(tp,fp,fn,hr)
        counts+=[tp,fp,fn]
        delays.extend(d)
        if emit:
            trace[name+'_target']=t;trace[name+'_found']=a
    if emit:np.savez(OUT/emit,**trace)
    lat=np.percentile(delays,[50,95])*64 if delays else [None,None]
    return dict(**measures(*counts,hr),per_class=out,held_onset_delta_median_ms=lat[0],held_onset_delta_p95_ms=lat[1])
def run_predictions(name,fold,db,parts):
    dest=OUT/(fold+'_'+name+'.npy')
    if dest.exists() and (OUT/(fold+'_'+name+'.timing.json')).exists():
        return np.load(dest,mmap_mode='r')
    tmp=dest.with_suffix('.partial.npy')
    p=np.lib.format.open_memmap(tmp,mode='w+',dtype='f',shape=(len(db),13))
    t=time.monotonic()
    if name not in parts:
        net,_=load(name)
        for start in range(0,len(db),32768):
            sl=slice(start,start+32768)
            p[sl]=predict(net,tensor(db[sl]['x']))
        npar=sum(x.numel() for x in net.parameters())
        ckpt=REF[name] if name in REF else OUT/(name+'.pt')
        info=dict(checkpoint=str(ckpt),sha256=sha(ckpt),parameters=npar)
    else:
        p.fill(0)
        for k in parts[name]:
            p+=np.load(OUT/(fold+'_'+k+'.npy'),mmap_mode='r')
        p/=len(parts[name])
        if name=='SML-stable':
            stabilize(p,db['rec'].astype('i8')*1000000+db['sample'].astype('i8')//128)
        info=dict(members=parts[name],parameters=sum(read(fold+'_'+k+'.timing.json')['parameters'] for k in parts[name]))
    del p
    tmp.replace(dest)
    write(fold+'_'+name+'.timing.json',dict(**info,seconds=time.monotonic()-t,frames=len(db),timing='CPU batched heads and data transfer; ensemble timings for aggregation only'))
    return np.load(dest,mmap_mode='r')
def fold_arrays(fold):
    db=data(fold)
    assert len(db)==read(fold+'.json')['kept']==read(fold+'.json')['frames']
    y=db['y'].copy()
    clock=db['rec'].astype('i8')*1000000+db['sample'].astype('i8')//128
    assert (np.diff(clock)>0).all() and (db['sample'].max()//128)<999900
    np.savez(OUT/(fold+'_targets.npz'),labels=y,record_id=db['rec'],start_sample=db['sample'],clock=clock,classes=POSES)
    return db,y,clock
def measure(name,fold,db,y,c,parts,limits=None):
    tic=time.monotonic()
    p=run_predictions(name,fold,db,parts)
    if limits is None: m=scores(y,p)
    else:
        # Fixed validation operating point. Only ranking metrics computed on test.
        aps=[average_precision(a,b,calibrate=False)[0] for a,b in zip(y.T,p.T)]
        m={'mAP':float(np.mean(aps)), 'AP':dict(zip(POSES,aps)),'thresholds':limits}
    m['events']=events(y,p,m['thresholds'],c,fold+'_'+name+'_events.npz')
    if name in REF:
        net,th=load(name)
        m['original_thresholds']=th.tolist()
        m['original_events']=events(y,p,th,c)
    m['evaluation_seconds']=round(time.monotonic()-tic,3)
    m.update(read(fold+'_'+name+'.timing.json'))
    log(name,fold,'mAP',round(m['mAP'],6),'event F1',round(m['events']['F1'],5),'s',m['evaluation_seconds'])
    return m
def validation(stages,ensembles):
    db,y,clock=fold_arrays('validation')
    result=read('validation_results.json') if (OUT/'validation_results.json').exists() else {}
    for name in list(REF)+stages+list(ensembles):
        if name in result:continue
        if name in stages:assert read(name+'_curve.json')['complete']
        result[name]=measure(name,'validation',db,y,clock,ensembles)
        write('validation_results.json',result)
    return result
def lock(stages,ensembles):
    assert not (OUT/'locked.json').exists()
    results=validation(stages,ensembles)
    winner=max(results,key=lambda k:results[k]['mAP'])
    new=max([*stages,*ensembles],key=lambda k:results[k]['mAP'])
    old=max(REF,key=lambda k:results[k]['mAP'])
    write('locked.json',dict(selected=winner,best_new=new,best_reference=old,stages=stages,ensembles=ensembles,
              models=list(results),results_sha256=sha(OUT/'validation_results.json'),extension_sha256=sha(OUT/'extension.json'),hashes={k:r['sha256'] for k,r in results.items() if 'sha256' in r},
              thresholds={k:r['thresholds'] for k,r in results.items()},protocol_sha256=sha(OUT/'protocol.json')))
    log('locked',winner,'best reference',old)
def test():
    lockinfo=read('locked.json')
    assert lockinfo['results_sha256']==sha(OUT/'validation_results.json') and lockinfo['protocol_sha256']==sha(OUT/'protocol.json')
    for k,h in lockinfo['hashes'].items():assert h==sha(REF[k] if k in REF else OUT/(k+'.pt'))
    people=[set(read(f+'.json')['subjects']) for f in ('train','validation','test')]
    assert len(set.union(*people))==sum(map(len,people))
    db,y,clock=fold_arrays('test')
    result=read('test_results.json') if (OUT/'test_results.json').exists() else {}
    for name in lockinfo['models']:
        if name in result:continue
        result[name]=measure(name,'test',db,y,clock,lockinfo['ensembles'],lockinfo['thresholds'][name])
        write('test_results.json',result)
    assert all(sha(path)==read('frozen.json')['historical'][k] for k,path in REF.items())
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='--references':validation([],{})
    elif mode=='--validate':validation(list(cfg['widths']),{'SML':['S','M','L'],'ML':['M','L'],'SML-stable':['S','M','L']})
    elif mode=='--lock':lock(list(cfg['widths']),{'SML':['S','M','L'],'ML':['M','L'],'SML-stable':['S','M','L']})
    elif mode=='--test':test()
    else:raise ValueError(mode)
