"""Secondary comparison on the exact previously inspected Task 003 pilot. Never use to tune."""
from evaluate import *
def main():
    conf=read('locked.json')
    old=OUT.parent/'Nelloz-Orchestrator-003'
    manifest=json.loads((OUT.parent/'Nelloz-Orchestrator-001'/'split_manifest.json').read_text(encoding='utf8'))['records']
    parts=[];names=[];people=set()
    for i,(fold,filename,stage,who) in enumerate(manifest):
        if fold!='test':continue
        assert who not in read('validation.json')['subjects']
        names.append(Path(filename).name)
        people.add(who)
        with np.load(filename) as z:
            a=z['angles'];at=z['frame'];y=z['truth']
        with np.load(ARCH.parent/'emg2pose-spectral'/Path(filename).name) as z:
            spec=z['emg']
        parts.append((features(a,at,spec),y,at//128,np.full(len(a),i)))
    assert not people&set(read('train.json')['subjects'])
    x,y,f,rec=map(np.concatenate,zip(*parts))
    with np.load(old/'S0-predictions.npz') as z:
        hit=z['fold']=='test'
        assert np.array_equal(f,z['frames'][hit]) and np.array_equal(y,z['labels'][hit])
        base=z['scores'][hit];orig=z['thresholds']
    c=rec*1000000+f
    preds={};metrics={}
    for k in conf['models']:
        if k in conf['ensembles']:
            p=np.mean([preds[part] for part in conf['ensembles'][k]],axis=0)
            if k=='SML-stable':stabilize(p,c)
        else:
            net,_=load(k)
            p=predict(net,tensor(x))
        preds[k]=p
        ap={pose:average_precision(a,b,False)[0] for pose,a,b in zip(POSES,y.T,p.T)}
        metrics[k]=dict(mAP=float(np.mean(list(ap.values()))),AP=ap,events=events(y,p,conf['thresholds'][k],c))
    delta=float(np.max(np.abs(preds['S0']-base)))
    score0=events(y,base,orig,c)
    assert delta<1e-4 and [score0[j] for j in ('TP','FP','FN')]==[450,570,888]
    print('historical replay',len(y),'frames',len(people),'people',len(names),'recordings',delta,flush=True)
    print({k:round(obj['mAP'],5) for k,obj in metrics.items()})
    np.savez(OUT/'historical_pilot.npz',labels=y,record_id=rec,frame=f,**preds)
    write('historical_pilot.json',dict(records=names,people=sorted(people),frames=len(y),models=metrics,
          S0_max_score_difference=delta,S0_original_events=score0,
          note='Identical subjects, recordings, labels and frame timestamps to Task 003. Historical pilot. Not independent of the larger archive. New event thresholds are fixed on the current validation cohort.'))
if __name__=='__main__':main()
