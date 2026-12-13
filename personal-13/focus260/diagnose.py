from evaluate260 import *
import inspect
body=inspect.getsource(candidate)
assert 'k==10,.80' in body
exec(body.replace("def candidate(","def without_special(").replace("k==10,.80","k==10,params['risk']"))
from confirm260 import selective
def run(name,op):
    aa,b,c=[np.load(out/f'{name}-{seed}.npy').astype('d') for seed in (551,552,553)]
    q,trig=predict(dict(a,a=aa,b=(b+c)/2),read(src/'policy.json'))
    p,l=frame(q,trig,a['g'],a['ctx'],a['rest'],cfg)
    k,v,s=op(p,trig,l,cfg,a['ctx'])
    return [p,k,v,s]
f=np.load(out/'folds.npy')
for name,op in [('default',candidate),('shared-context',without_special),('selective',selective)]:
    pred=run('full',op)
    group=score(pred,['control','daily'])
    for i in range(3):
        fold=run('fold'+str(i),op)
        for t,r in zip(pred,fold):t[f==i]=r[f==i]
    r=score(pred,['train','dev','test'])
    save('diagnostic-'+name,dict(oof=r,control_day=group))
    print(name,r['TP'],r['FP'],r['per_class']['wiggle'],group['daily_FP'],group['TP'],group['FP'],group['per_class']['wiggle'])
    if name=='default':
        assert r['events']==read(out/'all108-oof.json')['events']
        assert group['events']==read(out/'control-day-full.json')['events']
        t=np.concatenate([d[3] for d in ds])
        key=np.repeat(e['ids'],e['lens'])
        for d in ds[:20]:
            for st,k in d[4]:
                if k==10:
                    ix=(key==d[1])&(t>=st)&(t<=st+2.125)&(pred[1]==10)
                    hit=any(ev['run']==d[1] and ev['actual']==10 and ev['predicted']==10 for ev in r['events'])
                    if not hit:print('miss',ix.sum(),np.max(pred[2][ix],initial=0),np.max(a['ctx'][ix],initial=0),sum(pred[3][ix]>0))

