"""Supplementary false positive operating points. Never use historical results for calibration."""
from evaluate import *
BUDGETS=(1,10,60,300)
def thresholds(y,p,clock):
    hours=len(clock)*.064/3600
    limits={str(b):[] for b in BUDGETS}
    expected={str(b):[] for b in BUDGETS}
    for j,h in enumerate(HOLD_FRAMES):
        true=intervals(y[:,j],clock,h)
        # min trailing score equals the highest threshold which would sustain this hold.
        vals=np.ascontiguousarray(p[:,j])
        take=np.lib.stride_tricks.sliding_window_view(vals,h).min(axis=1)
        ends=clock[h-1:]
        ok=ends-clock[:len(ends)]==h-1
        good=np.flatnonzero(ok)
        order=good[np.argsort(-take[good])]
        vals=take[order]
        options=[(0,0,1.01)]
        grid=np.unique(np.geomspace(1,max(2,len(order)//2),61).round().astype(int))
        for n in grid:
            threshold=vals[n-1]
            n2=np.searchsorted(-vals,-threshold,side='right') if n<len(vals) and vals[n]==threshold else n
            f=np.sort(ends[order[:n2]])
            onset=f[np.r_[True,np.diff(f)>1]]
            tp,fp,_,_=count_events(onset,true,2)
            options.append((int(tp),-int(fp),float(threshold)))
        for b in BUDGETS:
            tp,negfp,limit=max(o for o in options if -o[1]<=b*hours/len(POSES))
            limits[str(b)].append(limit)
            expected[str(b)].append((tp,-negfp))
    return limits,expected
def evaluate_points(k,fold,y,c,point=None):
    p=np.load(OUT/(fold+'_'+k+'.npy'),mmap_mode='r')
    if point is None:
        assert fold=='validation'
        limits,count=thresholds(y,p,c)
    else:limits={b:v['thresholds'] for b,v in point.items()}
    result={}
    for b,th in limits.items():
        stats=events(y,p,th,c)
        if fold=='validation':
            assert np.array_equal(count[b],[[v['TP'],v['FP']] for v in stats['per_class'].values()])
            assert stats['false_activations_per_hour']<=int(b)
        result[b]=dict(thresholds=th,muted_classes=[s for s,v in zip(POSES,th) if v>1],**stats)
        print(fold,k,b,round(stats['false_activations_per_hour'],3),round(stats['recall'],5),flush=True)
    return result
def run(fold,models):
    file=fold+'_budgets.json'
    result=read(file) if (OUT/file).exists() else {}
    with np.load(OUT/(fold+'_targets.npz')) as z:
        y=z['labels'];c=z['clock']
    for k in models:
        if k not in result:
            fixed=read('validation_budgets.json')[k] if fold=='test' else None
            result[k]=evaluate_points(k,fold,y,c,fixed)
            write(file,result)
if __name__=='__main__':
    group=sys.argv[1]
    if group=='--check':run('validation',['12k','S','M'])
    elif group in ['validation','test']:
        lockinfo=read('locked.json')
        assert lockinfo['extension_sha256']==sha(OUT/'extension.json')
        run(group,[lockinfo['best_reference'],lockinfo['best_new']])
