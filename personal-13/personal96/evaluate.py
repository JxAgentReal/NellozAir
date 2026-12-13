"""Selection only on dev (76-80). Freeze before evaluating newer sessions."""
from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'three_stage'))
from cascade import *
from scipy.special import softmax
db=joblib.load(here/'cache.joblib')
pars,cfg=joblib.load(here/'decision.joblib')
pol=json.load(open(here/'variants.json'))['primary']
names=pars['classes'][:13]
spec=json.load(open(out/'splits.json'))
def inputs(tag):
    ds=[db[k] for k in spec[tag]['test']]
    old=np.load(here/(tag+'.npy'))
    p=np.load(out/(tag+'_net0_551.npy'))
    t=np.mean([np.load(out/(tag+'_net1_'+str(i)+'.npy')) for i in [552,553]],0)
    full=np.concatenate([d[9] for d in ds]);day=np.concatenate([d[6] for d in ds])
    gate=np.load(here/(tag+'_intent.npz'))['mined']
    ctx=np.load(here/(tag+'_context.npy'))
    return ds,full,day,gate,ctx,(old,p,t)
def mixture(par,a):
    old,p,t=a
    if par['w']==0:return old
    logits=np.log(np.maximum(old,1e-10))*(1-par['w'])+par['w']*(par['lag']*t+(1-par['lag'])*p)
    logits[:,13]+=par['bg']
    return softmax(logits,axis=1)
def evaluate(par,pack,save=False):
    ds,y,day,g,ctx,a=pack
    q=mixture(par,a)
    r=replay([d[:7] for d in ds],q,g,Cascade(pars,cfg,dict(pol,context_limit=par['wiggle'])),save,ctx)
    valid=(y>=0)&~day
    ap=average_precision_score(y[valid,None]==np.arange(13),q[valid,:13],average=None)
    r.update(setting=par,AP=dict(zip(names,ap)),mAP=ap.mean(),minAP=ap.min(),over96=int((ap>=.96).sum()),
             gesture_F1=2*r['TP']/(2*r['TP']+r['FP']-r['daily_FP']+r['FN']))
    return r
def choose():
    data=inputs('dev')
    params=[dict(w=0,lag=0,bg=0,wiggle=.80)]
    for w in [.35,.65,1.]:
        for lag in [0,.5,1.]:
            for bg in [-.45,0,.45]:
                for wiggle in [.65,.8]:params.append(dict(w=w,lag=lag,bg=bg,wiggle=wiggle))
    runs=[evaluate(z,data) for z in params]
    def merit(x):return .55*x['mAP']+.15*x['minAP']+.30*x['F1']-.012*x['daily_FP']
    eligible=[x for x in runs[1:] if x['daily_FP']<=runs[0]['daily_FP']+1 and x['F1']>=runs[0]['F1']-.015]
    best=max(eligible or runs[1:],key=merit)
    for x in [runs[0],best]+sorted(runs[1:],key=merit,reverse=True)[:3]:
        print(x['setting'],*[round(x[m],4) for m in ['mAP','minAP','F1','daily_FP']])
    (out/'validation.json').write_text(json.dumps(runs))
    (out/'lock.json').write_text(json.dumps(dict(baseline=params[0],candidate=best['setting'],instant=dict(w=1.,lag=0,bg=0,wiggle=.80),temporal=dict(w=1.,lag=1,bg=0,wiggle=.80),ensemble=dict(w=.65,lag=.5,bg=0,wiggle=.80)),indent=2))
def test(tag):
    options=json.load(open(out/'lock.json'))
    pack=inputs(tag)
    results={}
    for key,par in options.items():
        record=results[key]=evaluate(par,pack,True)
        print(tag,key,*[round(record[m],4) for m in ['mAP','minAP','over96','TP','FP','FN','daily_FP','gesture_F1']],flush=True)
    prior=json.load(open(here/'variants_results.json'))[tag]['primary']
    assert prior['confusion']==results['baseline']['confusion']
    np.savez_compressed(out/(tag+'-scores.npz'),labels=pack[1],day=pack[2],times=np.concatenate([d[3] for d in pack[0]]),**{k:mixture(v,pack[-1]) for k,v in options.items()})
    (out/(tag+'.json')).write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='lock':choose()
        else:test(tag)
