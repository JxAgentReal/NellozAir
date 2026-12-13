"""Reproducibility checks and descriptive prefix curve. No model selection or deployment."""
from benchmark import *
from collections import Counter

def causes(tag,model):
    rows=doc(HERE/(tag+'_'+model+'_onsets.json'))
    cnt=Counter()
    for row in rows:
        i=row['bin']
        if row['matched']:name='correct'
        elif row['everyday']:name='ordinary_activity'
        elif row['prompt']<0:name='between_prompts'
        elif events[row['prompt']]['gesture']!=row['gesture']:name='other_gesture_in_prompt'
        else:name='repeat_in_prompt'
        cnt[name]+=1
    return dict(cnt)

def audit(tag):
    data=doc(HERE/(tag+'.json'))
    plan=doc(HERE/(tag+'_split.json'))
    for split in plan:
        assert not set(split['training'])&set(split['testing'])
        assert not set(split['train_records'])&set(split['test_records'])
        assert all(not set(rec[fold==j])&set(split['train_records']) for j in split['testing'])
    for k,obj in data.items():
        w=obj['known_window'];mat=np.array(w['confusion'])
        assert mat.trace()==w['correct'] and mat.sum()==w['n']
        assert np.all(mat.sum(1)==w['n']//13)
        if 'events' not in obj:continue
        summary=obj['events']; assert summary['TP']+summary['FN']==w['n']
        with np.load(HERE/(tag+'_'+k+'_scores.npz')) as z:
            p=z['scores']; fired=z['onsets'];keep=z['eligible']
        assert fired.sum()==summary['TP']+summary['FP']
        assert int(fired[D['neg']].sum())==summary['everyday_false']
        # Recompute AP via counts at each distinct positive threshold, independent of sorting implementation.
        values=[]
        for j in range(13):
            score=p[keep,j];actual=y[keep,j];positives=score[actual]
            values.append(np.mean([np.count_nonzero(positives>=cut)/np.count_nonzero(score>=cut) for cut in positives]))
        assert abs(np.mean(values)-obj['mAP'])<1e-8
        trace=causes(tag,k)
        assert trace.get('correct',0)==summary['TP'] and sum(trace.values())==int(fired.sum())
        if k=='EMG_personal':
            # Verify streaming postprocessor invariance to perturbations after a cutoff.
            raw=np.load(HERE/(tag+'_predictions.npz'))[k]
            for r in np.unique(rec[keep]):
                ix=np.flatnonzero(rec==r)
                end=ix[len(ix)//2]
                alt=raw.copy()
                alt[end+1:]=0
                scores,pred=detect(k,alt,rec==r)
                head=ix[ix<=end]
                assert np.array_equal(scores[head],p[head]) and np.array_equal(pred[head]&valid[head,None],fired[head])
    return causes(tag,'EMG_personal')

def curve():
    rows=[];test=[9,10];te=np.isin(fold,test);ids=np.flatnonzero(np.isin(eround,test))
    for k in (1,3,5,8):
        fit=(fold<=k)&valid
        pos=fit&y.any(1)
        bg=np.flatnonzero(fit&D['bg'])
        chosen=np.sort(np.r_[np.flatnonzero(pos)[::2],bg[::8]])
        p=np.full(y.shape,np.nan)
        p[te]=rbf(D['s'][chosen],y[chosen].astype('d'),D['s'][te])
        if k==8:
            existing=np.load(HERE/'chronological_predictions.npz')['EMG_personal']
            assert np.allclose(p[te],existing[te],atol=1.e-6)
        cue=np.stack([p[(group==i)&y.any(1)].mean(0) for i in ids])
        m=stream('EMG_personal',p,te,ids,'prefix_'+str(k))
        rows.append(dict(training_rounds=list(range(1,k+1)),test_rounds=test,mAP=m['mAP'],
                          known_window_correct=int((cue.argmax(1)==labels[ids]).sum()),known_window_n=len(ids),
                          events=m['events']))
    write('prefix_curve.json',rows)
    return rows

if __name__=='__main__':
    report={}
    for tag in ['chronological','leave_one_round_out']:
        report[tag]=audit(tag)
    assert sorted(j for pair in doc(HERE/'leave_one_round_out_split.json') for j in pair['testing'])==list(range(1,11))
    audit_info=doc(HERE/'audit.json')
    assert all(sha(OLD/f)==h for f,h in [('L.pt',audit_info['frozen_head'])])
    report['verification']='Round isolation, AP recomputation, event counts, classifier prefix parity and checkpoint hash passed.'
    write('sanity_checks.json',report)
    print(report)
    for r in curve():print(len(r['training_rounds']),r['known_window_correct'],r['mAP'],r['events']['TP'],r['events']['FP'],flush=True)
