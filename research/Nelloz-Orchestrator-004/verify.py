"""Regression checks on the validation cache plus immutable split and checkpoint audits."""
from evaluate import *
def main():
    from train_meta_gesture_head import validation_roster,roster
    assert SEED==cfg['seed']
    assert read('frozen.json')['protocol']==sha(OUT/'protocol.json')
    assert all(sha(p)==read('frozen.json')['historical'][k] for k,p in REF.items())
    info={};seen=set();filenames=set()
    for part in ('train','validation','test'):
        m=read(part+'.json')
        who=set(m['subjects'])
        assert not seen&who
        seen|=who
        if part=='train':assert not who&(validation_roster(ARCH)|roster(ARCH))
        if part=='validation':assert who<=validation_roster(ARCH)
        if part=='test':assert who<=roster(ARCH)
        total=0
        for fn,user,start,n,available in m['records']:
            assert fn not in filenames and fn.split('--')[1]==user and user in who
            filenames.add(fn)
            assert total==start and n<=available and (part=='train' or n==available)
            total+=n
        assert total==m['kept']==len(data(part))
        info[part]=dict(people=len(who),recordings=len(m['records']),frames=m['frames'],used=total,
                        missing_or_empty_records=len(m['excluded']),hours=m['frames']*.064/3600)
    # Independent AP check with tied scores: sum precision contributions at positive cutoffs.
    rng=np.random.default_rng(SEED)
    for i in range(50):
        y=rng.random(64)<.24;p=rng.integers(1,9,64).astype('f')/10
        expected=np.mean([y[p>=q].mean() for q in p[y]])
        assert abs(average_precision(y,p)[0]-expected)<1e-8
    db=data('validation')
    samples=0;worst=0.;names=[]
    for name in cfg['widths']:
        if (OUT/(name+'.pt')).exists():
            net,_=load(name)
            names.append((name,net))
    for fn,user,start,n,_ in read('validation.json')['records'][:24]:
        if n<12:continue
        with np.load(ARCH/'teacher-windows'/fn) as z:
            a=z['angles'];at=z['frame'];y=z['truth']
        with np.load(ARCH/'features'/fn) as z:emg=z['emg']
        full=features(a,at,emg)
        assert np.array_equal(full,db[start:start+n]['x'])
        assert np.array_equal(y,db[start:start+n]['y'])
        for cut in [1,n//3,n-3]:
            prefix=features(a[:cut],at[:cut],emg[:(at[cut-1]+128)//128])
            assert np.array_equal(prefix,full[:cut])
            for _,net in names:
                err=abs(predict(net,tensor(prefix))[-1]-predict(net,tensor(full))[cut-1]).max()
                worst=max(worst,float(err))
            samples+=1
    assert worst<2e-5
    # Compare offset-packed event matching with slow recording-by-recording matching.
    m=read('validation_results.json')['S0']
    preds=np.load(OUT/'validation_S0.npy',mmap_mode='r')
    t=m['thresholds']
    counts=np.zeros((13,3),'i8')
    for _,_,start,n,_ in read('validation.json')['records'][:40]:
        sl=slice(start,start+n)
        f=db[sl]['sample']//128
        for j,h in enumerate(HOLD_FRAMES):
            gt=intervals(db[sl]['y'][:,j],f,h)
            pd=intervals(preds[sl,j]>=t[j],f,h)
            counts[j]+=count_events(pd[:,0],gt,2)[:3]
    cm=db[:start+n]
    c=cm['rec'].astype('i8')*1000000+cm['sample']//128
    alt=events(cm['y'],preds[:len(cm)],t,c)
    assert np.array_equal(counts,[[alt['per_class'][k][col] for col in ['TP','FP','FN']] for k in POSES])
    report=dict(split=info,subject_overlap=0,repeated_filenames=0,prefix_checks=samples,
                heads_checked=[a for a,_ in names],max_prefix_score_difference=worst,
                ap_tie_tests=50,event_parity_recordings=40,reference_hashes_unchanged=True,
                caveats='Checks on cached trailing features. They do not certify packet timing, tracking-gap selection or continuous raw-sensor availability.')
    write('checks.json',report);print(report)
if __name__=='__main__':main()
