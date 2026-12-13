"""Only dev streams. Treat dense background differently from unanimous neural evidence."""
from compare import *
def select2():
    a,ds=load('dev')
    before=metrics(a['q'],a)
    grid=[]
    for mix,neutral,boost in itertools.product([[.22,.18,.27,.33],[.30,.20,.20,.30],[.20,.30,.15,.35],[.30,.15,.4,.15],[.35,.35,0.,.30],[.35,.25,.35,.05]],[.4,.5,.6],[.6,1.2,1.8,2.4,3.]):
        par=dict(activity_mix=mix,neutral=neutral,boost=boost)
        p,level=compute(a,par)
        m=metrics(p,a)
        risk=.42*np.log(m['daily_PPL'])+.23*np.log(m['pause_PPL'])+.35*np.log(m['PPL'])
        grid.append(dict(opts=par,risk=risk,peak=max(m['per_class_ppl'].values()),daily=m['daily_PPL'],ppl=m['PPL'],pause=m['pause_PPL']))
    save('dev-rest',grid)
    rows=[]
    for mix in {tuple(a['opts']['activity_mix']) for a in grid}:
        settings=min([item for item in grid if item['peak']<3.45 and tuple(item['opts']['activity_mix'])==mix],key=lambda item:item['risk'])
        par=settings['opts'];p,level=compute(a,par)
        for classic,veto in itertools.product([0.,.15,.3],[0.,.3,.4,.5,.6]):
            par.update(classic=classic,verify=veto)
            pred=candidate(p,a['trig'],level,par)
            for votes in (3,4,5):
                group=[]
                for thr in [.55,.60,.65,.7,.75,.80]:
                    opt=dict(par,threshold=thr,votes=votes)
                    r=evaluate(ds,*pred,opt)
                    merit=r['F1']-.012*r['daily_FP']-.000035*r['cue_to_hit_ms'][0]-.2*settings['risk']
                    group.append(dict(policy=opt,merit=merit,peak=settings['peak'],daily=settings['daily'],**r))
                for i,x in enumerate(group):
                    x['stable']=.7*x['merit']+.3*np.mean([v['merit'] for v in group[max(i-1,0):i+2]])
                rows.extend(group)
    ok=[v for v in rows if v['TP']>=56 and v['daily_FP']<=1]
    best=max(ok or rows,key=lambda x:x['stable'])
    save('dev-odds-options',rows)
    save('policy-odds',best['policy'])
    print('chosen',best,'eligible',len(ok),flush=True)
if __name__=='__main__':select2()
