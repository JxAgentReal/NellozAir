"""Evaluate short taps at the same or earlier deadline. Freeze before paired evaluation."""
from compare import *
def choose():
    a,ds=load('dev')
    par=json.load(open(here/'policy-gate.json'))
    p,l=compute(a,par)
    signal=candidate(p,a['trig'],l,par,a['ctx'])
    options=[]
    for n,thr,cool in itertools.product([2,3,4],[.60,.65,.7,.75,.80],[1.5,1.7,1.9]):
        op=dict(par,tap_votes=n,tap_threshold=thr,cooldown=cool)
        r=evaluate(ds,*signal,op,True)
        idx=[7,8,9]
        ev=[e for e in r['events'] if e['predicted']==e['actual'] and e['actual'] in idx]
        timeline={(d[1],j):ts for d in ds for ts,j in d[4]}
        delay=np.mean([e['seconds']-timeline[e['run'],e['actual']] for e in ev])
        score=r['F1']-.014*r['daily_FP']-.025*delay-.002*abs(cool-1.7)
        options.append(dict(params=op,merit=score,delay=delay,**{k:r[k] for k in ['TP','FP','FN','daily_FP','gesture_F1']}))
    best=max(options,key=lambda c:(c['merit'],c['params']['tap_threshold']))
    print('dev choice',best)
    save('dev-taps',options)
    save('command',best['params'])
def test(tag):
    a,ds=load(tag)
    par=json.load(open(here/'command.json'))
    p,l=compute(a,par)
    signal=candidate(p,a['trig'],l,par,a['ctx'])
    r=evaluate(ds,*signal,par,True)
    r.update(metrics(p,a))
    r['daily_seconds']=float(a['day'].sum())/8
    print(tag,r['TP'],r['FP'],r['FN'],r['daily_FP'],r['gesture_F1'],r['cue_to_hit_ms'],flush=True)
    save(tag+'-timed',r)
if __name__=='__main__':
    choose()
    for tag in ['dev','transfer','current','within','nodaily']:test(tag)
