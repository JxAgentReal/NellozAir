from pathlib import Path
import sys,json,joblib,itertools,numpy as np
out=Path(__file__).resolve().parent
src=out.parent/'adapt240'
sys.path[:0]=[str(src),str(out.parent/'command230')]
import study as old
from compare import classes,frame,candidate,evaluate,metrics
from filter250 import apply
def save(k,v):(out/(k+'.json')).write_text(json.dumps(v,indent=2,allow_nan=False))
def read(p):return json.loads(p.read_bytes())
days=joblib.load(out/'daily.joblib')
data=joblib.load(out/'daily-240.joblib')
def inputs(group):
    tag='pilot' if group in ('dev','test') else group
    ds,x=old.fetch(tag,group)
    cp=np.load(out/(tag+'-activity.npz'))
    use=np.repeat([k in old.split[group] for k in old.sp[tag]['test']],[len(old.db[k]['y']) for k in old.sp[tag]['test']]) if tag=='pilot' else slice(None)
    y=cp['y'][use]
    assert np.array_equal(x['y'],y)
    x['activity']=cp['raw'][use]
    x['q'],x['trig']=old.predict(x,read(src/'policy.json'))
    if group in ('dev','full'):
        name='second0' if group=='dev' else 'holdout0'
        dd=days[name]
        extra=dict(data[name],activity=cp['unseen'])
        ds=ds+[dd[:7]]
        x={k:np.concatenate([x[k],extra[k]]) for k in ('q','trig','activity','rest','y','g','ctx','day')}
    return ds,x
def score(ds,x,op,detail=False,file=None):
    mix=op['mix']
    p,l=frame(x['q'],x['trig'],x['g'],x['ctx'],(1-mix)*x['rest']+mix*x['activity'],old.cfg)
    k,v,s=candidate(p,x['trig'],l,old.cfg,x['ctx'])
    p,s=apply(p,s,x['activity'],op)
    # Recompute confidence support after adjusting the background odds.
    k,v,s2=candidate(p,x['trig'],l,old.cfg,x['ctx'])
    s=np.where(s<0,-abs(s2),s2)
    result=evaluate(ds,k,v,s,old.cfg,detail)
    if detail:
        result.update(metrics(p,x),seconds=float(x['day'].sum())/8)
        if file:
            save(file,result)
            np.savez_compressed(out/(file+'.npz'),keys=[d[1] for d in ds],lens=[len(d[3]) for d in ds],p=p,activity=x['activity'],y=x['y'],times=np.concatenate([d[3] for d in ds]),score=s,day=x['day'])
    else:
        pos=(x['y']>=0)&(x['y']<13)
        day=x['day']
        pause=(x['y']==13)&~day
        loss=-np.log(p[np.arange(len(p)),x['y']].clip(1.e-10))
        result['loss']=[float(loss[z].mean()) for z in [pos,day,pause]]
        result['merit']=result['gesture_F1']-.025*result['daily_FP']-.06*np.dot([1.,1.,.5],result['loss'])-.00001*result['cue_to_hit_ms'][0]
    return result
baseline=dict(mix=0.,min_activity=0.,strength=0.)
if __name__=='__main__':
    if 'select' in sys.argv:
        ds,x=inputs('dev')
        options=[]
        for mix,cut,b in itertools.product([0.,.5,1.],[0.,.2,.4,.6,.75],[0.,1.,2.,3.,4.]):
            op=dict(mix=mix,min_activity=cut,strength=b)
            res=score(ds,x,op)
            options.append(dict(params=op,**res))
        best=max(options,key=lambda o:(o['merit'],-o['params']['min_activity']))
        save('validation',options)
        save('policy',best['params'])
        print('choice',best,flush=True)
    for group in sys.argv[1:]:
        if group=='select':continue
        ds,x=inputs(group)
        for label,op in [('240',baseline),('250',read(out/'policy.json'))]:
            r=score(ds,x,op,True,group+'-'+label)
            print(group,label,*[round(r[key],4) if r[key] is not None else None for key in ('TP','FP','FN','daily_FP','gesture_F1','daily_accuracy','daily_PPL','PPL','mAP','pause_accuracy')],flush=True)
            if label=='240':
                ref=read(src/(group+'-240.json'))
                assert r['TP']==ref['TP'] and r['FP']-r['daily_FP']==ref['FP']-ref['daily_FP']
                if group in ('nodaily','transfer'):assert r['daily_FP']==ref['daily_FP']


