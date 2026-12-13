"""Paired delete-one-person jackknife, with ties grouped exactly and no frame IID assumption."""
from prepare import *
def ap_subset(n,h):
    if not h[-1]:return None
    d=np.diff(h,prepend=0)
    active=d>0
    return float((d[active]*(h[active]/n[active])).sum()/h[-1])
def class_ap(y,p,sub,num):
    order=np.argsort(-p)
    who=sub[order]
    ranked=p[order]
    positives=np.flatnonzero(y[order])
    n,h=np.unique(np.searchsorted(-ranked,-ranked[positives],side='right'),return_counts=True)
    total=np.cumsum(h)
    single=[];jack=[]
    for group in range(num):
        rows=who==group
        r=np.cumsum(rows,dtype='i4')[n-1]
        hits=np.cumsum(np.bincount(np.searchsorted(n,positives[rows[positives]]+1),minlength=len(n)))
        single.append(ap_subset(r,hits))
        jack.append(ap_subset(n-r,total-hits))
    return ap_subset(n,total),single,jack
def describe(value,leave_out):
    if not np.isfinite(leave_out).all():return None
    se=float(leave_out.std()*np.sqrt(len(leave_out)-1))
    return dict(estimate=value,jackknife_se=se,approximate_normal_95=[value-1.96*se,value+1.96*se],leave_one_out=leave_out.tolist())
def main():
    conf=read('locked.json'); names=[conf['best_reference'],conf['best_new']]
    scores=read('test_results.json')
    m=read('test.json')
    subjects=m['subjects']
    person=np.array([subjects.index(r[1]) for r in m['records']])
    with np.load(OUT/'test_targets.npz') as z:
        sub=person[z['record_id']]; y=z['labels']
    outcome={};loo={}
    for name in names:
        p=np.load(OUT/('test_'+name+'.npy'),mmap_mode='r')
        rows=[];jack=[]
        for j in range(len(POSES)):
            full,personal,delete=class_ap(y[:,j],np.ascontiguousarray(p[:,j]),sub,len(subjects))
            assert abs(full-scores[name]['AP'][POSES[j]])<1e-8
            rows.append(personal);jack.append(delete)
        loo[name]=np.asarray(jack,dtype=float).mean(0)
        personal={who:dict(zip(POSES,[a[index] for a in rows])) for index,who in enumerate(subjects)}
        outcome[name]=dict(individual_AP=personal,pooled_mAP=describe(scores[name]['mAP'],loo[name]))
    base,new=names
    delta=describe(scores[new]['mAP']-scores[base]['mAP'],loo[new]-loo[base])
    write('uncertainty.json',dict(subject_order=subjects,models=outcome,paired_improvement=delta,
          caveat='Delete one subject at a time on the same historical test. 95% normal approximation, conditional on models and subject mix. Not uncertainty about physical transfer. Null if removal eliminates a class.'))
    print('paired improvement',delta)
if __name__=='__main__':main()
