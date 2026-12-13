"""Round-disjoint comparisons on new studio recordings. No test threshold fitting."""
from source import HERE, OLD, POSES, np, doc, write, read, sha
from scaling import average_precision
from gesture_replay_metrics import HOLD_FRAMES
from scipy.linalg import solve
from scipy.ndimage import minimum_filter1d
import time, csv
D=dict(np.load(HERE/'windows.npz'))
events=doc(HERE/'events.json')
fold=D['fold']; rec=D['rec']; valid=D['valid']; y=D['y']; group=D['group']
labels=np.array([e['column'] for e in events]); eround=np.array([e['round'] for e in events])
assert len(events)==130 and y.shape[1]==13 and np.all(y.sum(1)<=1)
assert doc(HERE/'snapshot.json')['protocol_sha256']==sha(HERE/'protocol.json')
def kernel(q,z):
    # Fixed multi-scale RBF, bounded for atypical signal levels.
    d=np.maximum(((q*q).mean(1)[:,None]+(z*z).mean(1)[None,:])-(2/q.shape[1])*(q@z.T),0)
    return (.65*np.exp(-d*.5)+.35*np.exp(-d*.125))
def ridge(x,y,q):
    mu=x.mean(0);sd=x.std(0).clip(.0001)
    z=(x-mu)/sd
    target=y.mean(0)
    weights=solve(z.T@z+np.eye(x.shape[1])*.08*len(x),z.T@(y-target),assume_a='pos')
    return ((q-mu)/sd)@weights+target
def rbf(x,y,q,penalty=.08):
    mu=x.mean(0);sd=x.std(0).clip(.025)
    z=((x-mu)/sd).clip(-5,5)
    v=((q-mu)/sd).clip(-5,5)
    K=kernel(z,z).astype('d')
    weights=solve(K+np.eye(len(K))*penalty,y,assume_a="pos")
    return kernel(v,z)@weights
def clip_vector(i):
    # Segmentation oracle used only here, never in the streaming branches.
    a=D['s'][(group==i)&y.any(1),:16]
    return np.concatenate([a.mean(0),a.std(0),a.max(0),*[s.mean(0) for s in np.array_split(a,3)]])
clips=np.stack([clip_vector(i) for i in range(len(events))])
def run_split(tag,blocks):
    out={k:np.full(y.shape,np.nan) for k in ('L','L_personal','EMG_personal')}
    oracle=np.full((len(events),13),np.nan)
    test_mask=np.zeros(len(y),bool);qmask=np.zeros(len(events),bool)
    plan=[]
    for train,test in blocks:
        fit=np.isin(fold,train)&valid; query=np.isin(fold,test)
        assert not np.any(test_mask&query) and not np.any(fit&query)
        test_mask|=query
        pos=fit&y.any(1)
        bg=np.flatnonzero(fit&D['bg'])
        assert not (pos&D['bg']).any()
        all_idx=np.flatnonzero(fit&(pos|D['bg']))
        sample_idx=np.sort(np.r_[np.flatnonzero(pos)[::2],bg[::8]])
        out['L'][query]=D['p'][query]
        out['L_personal'][query]=ridge(D['h'][all_idx].astype('d'),y[all_idx].astype('d'),D['h'][query].astype('d'))
        out['EMG_personal'][query]=rbf(D['s'][sample_idx],y[sample_idx].astype('d'),D['s'][query])
        tr=np.isin(eround,train);te=np.isin(eround,test)
        qmask|=te
        oracle[te]=rbf(clips[tr],np.eye(13)[labels[tr]],clips[te],.10)
        plan.append(dict(training=train,testing=test,train_records=np.unique(rec[fit]).tolist(),test_records=np.unique(rec[query]).tolist(),
              training_frames=int(len(all_idx)),rbf_examples=int(len(sample_idx)),query_prompts=int(te.sum())))
    write(tag+'_split.json',plan)
    ids=np.flatnonzero(qmask)
    np.savez_compressed(HERE/(tag+'_predictions.npz'),**out,template=oracle,test_mask=test_mask,query_events=ids)
    result={};actual_labels=labels[ids]
    for k,p in out.items():
        scores=np.stack([p[(group==i)&y.any(1)].mean(0) for i in ids])
        result[k]=dict(known_window=classification(actual_labels,scores),**stream(k,p,test_mask,ids,tag))
    result['EMG_template']={'known_window':classification(actual_labels,oracle[qmask])}
    write(tag+'.json',result)
    for k,m in result.items():
        e=m.get('events',{})
        print(tag,k,'mAP',m.get('mAP'),'known cues correct',m['known_window']['correct'],'of',len(ids),
              'events',*[e.get(a) for a in ('TP','FP','FN','F1','everyday_false')],flush=True)
    return result
def classification(true,scores):
    pred=scores.argmax(1)
    mat=np.bincount(true*13+pred,minlength=169).reshape(13,13)
    return dict(correct=int((pred==true).sum()),n=int(len(true)),accuracy=float(np.mean(pred==true)),confusion=mat.tolist(),
                correct_per_class=dict(zip(POSES,mat.diagonal().tolist())),predictions=pred.tolist())
def detect(k,p,selection):
    raw=np.full_like(p,np.nan);found=np.zeros_like(y)
    thresholds=read('locked.json')['thresholds']['L']
    for r in np.unique(rec[selection]):
        rows=np.flatnonzero(rec==r)
        a=p[rows]
        if k=='L':
            raw[rows]=a
            for j,h in enumerate(HOLD_FRAMES):
                on=a[:,j]>=thresholds[j]
                held=np.convolve(on.astype('i4'),np.ones(h,'i4'),'full')[:len(on)]>=h
                found[rows,j]=held&~np.r_[False,held[:-1]]
        else:
            # One trailing EMA per class, no ground-truth cuts. State resets only on a new raw file.
            last=np.zeros(13);next_allowed=0;active=-1;previous=-1
            for t,idx in enumerate(rows):
                last=.55*a[t]+.45*last
                raw[idx]=last
                order=np.argsort(last)
                j=order[-1]
                if active>=0 and last[active]<.15:active=-1
                winner=int(j) if last[j]>=.32 and last[j]-last[order[-2]]>=.06 else -1
                if winner>=0 and winner==previous and t>=next_allowed and active<0:
                    found[idx,winner]=True
                    next_allowed=t+14;active=winner
                previous=winner
    return raw,found
def quality(tp,fp,fn):
    tp,fp,fn=map(int,(tp,fp,fn))
    return dict(TP=tp,FP=fp,FN=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),
                F1=2*tp/(2*tp+fp+fn))
def stream(k,p,selection,ids,tag):
    a,pred=detect(k,p,selection)
    keep=selection&valid
    pred=pred&keep[:,None]
    truth=y[keep];sc=a[keep]
    assert np.isfinite(sc).all()
    hit=set();counts=np.zeros((13,3),'i4');clocks=[];daily=0
    trace=[]
    for i,j in zip(*np.nonzero(pred)):
        g=int(group[i])
        ok=g>=0 and labels[g]==j and g not in hit
        if ok:hit.add(g);clocks.append(float(D['elapsed'][i]))
        daily+=int(D['neg'][i])
        counts[j,0 if ok else 1]+=1
        trace.append(dict(bin=int(i),round=int(fold[i]),record=int(rec[i]),band_us=int(D['clock'][i]),
                          prompt=g,gesture=POSES[j],matched=bool(ok),everyday=bool(D['neg'][i])))
    for i in ids:
        if i not in hit:counts[labels[i],2]+=1
    write(tag+'_'+k+'_onsets.json',trace)
    ap={};per={}
    for j,key in enumerate(POSES):
        ap[key]=average_precision(truth[:,j],sc[:,j],False)[0]
        per[key]=dict(AP=ap[key],**quality(*counts[j]))
    total=quality(*counts.sum(0))
    total.update(everyday_false=daily,everyday_seconds=float(np.sum(D['neg']&keep)*.064),valid_seconds=float(keep.sum()*.064),
                 false_per_minute=total['FP']/(keep.sum()*.064/60),cue_to_detection_median_ms=float(np.median(clocks)) if clocks else None)
    per_round=[]
    for i in np.unique(fold[keep]):
        rows=(fold==i)&keep
        per_round.append(dict(round=int(i),mAP=float(np.mean([average_precision(y[rows,j],a[rows,j],False)[0] for j in range(13)])),
                              events_correct=int(sum(events[h]['round']==i for h in hit))))
    np.savez_compressed(HERE/(tag+'_'+k+'_scores.npz'),scores=a,onsets=pred,eligible=keep)
    return dict(mAP=float(np.mean(list(ap.values()))),events=total,per_class=per,per_round=per_round)
if __name__=='__main__':
    all_rounds=list(range(1,11))
    run_split('chronological',[(all_rounds[:8],all_rounds[8:])])
    run_split('leave_one_round_out',[([j for j in all_rounds if i!=j],[i]) for i in all_rounds])
