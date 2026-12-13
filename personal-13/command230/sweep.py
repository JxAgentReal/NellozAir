from compare import *
def tune():
    a,ds=load('dev')
    par=json.load(open(here/'policy-odds.json'))
    par.pop('verify')
    p,l=compute(a,par)
    options=[]
    for threshold_c,ind,risk,evidence in itertools.product([0.,.15],[.06,.15,.25,.35],[.25,.4,.55],[.35,.45,.55,.65]):
        rule=dict(par,classic=threshold_c,independent=ind,risk=risk,evidence=evidence)
        pred=candidate(p,a['trig'],l,rule,a['ctx'])
        for votes in (2,3,4):
            group=[]
            for thr in [.55,.60,.65,.70,.75]:
                opt=dict(rule,votes=votes,threshold=thr)
                v=evaluate(ds,*pred,opt)
                score=v['F1']-.014*v['daily_FP']-.000032*v['cue_to_hit_ms'][0]
                group.append(dict(policy=opt,merit=score,**v))
            for i,r in enumerate(group):
                r['stable']=.6*r['merit']+.4*np.mean([v['merit'] for v in group[max(0,i-1):i+2]])
            options.extend(group)
    ok=[v for v in options if v['TP']>=57 and v['daily_FP']<=1]
    win=max(ok or options,key=lambda r:(r['stable'],r['policy']['independent']))
    print(len(ok),win)
    save('dev-gate-selection',options)
    save('policy-gate',win['policy'])
if __name__=='__main__':tune()
