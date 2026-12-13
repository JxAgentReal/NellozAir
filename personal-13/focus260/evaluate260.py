from pathlib import Path
import sys,json,joblib,numpy as np,hashlib
out=Path(__file__).resolve().parent
src=out.parent/'adapt240'
rest=out.parent/'rest250'
sys.path[:0]=[str(out.parent/n) for n in ('command230','focus220','rest250')]
from compare import evaluate,metrics,candidate,frame,classes
from rest import features,fast_predict
from filter250 import apply
from calibration import transform,softmax
def read(p):return json.loads(p.read_bytes())
def save(k,v):(out/(k+'.json')).write_text(json.dumps(v,indent=2,allow_nan=False))
weights=read(out.parent/'focus220/motion/calibration.json')['weights']
s=(src/'study.py').read_text()
exec(s[s.index('def predict('):s.index('def run(')])
cfg=read(out.parent/'command230/policy-gate.json')
op=read(src/'policy.json')
rule=read(rest/'policy.json')
e=np.load(out/'extra.npz')
ds,sets=joblib.load(out/'streams.joblib')
a={k:np.concatenate([x[k] for x in sets]) for k in sets[0]}
parts=np.repeat(e['parts'],e['lens'])
activity_model=joblib.load(rest/'full-activity.joblib')
activity=np.array([fast_predict(activity_model,r) for r in features(e['long'],e['short'])])
a['z']=np.load(out/'motion.npy').astype('d')
def compute(name,gate):
    aa,b,c=[np.load(out/f'{name}-{seed}.npy').astype('d') for seed in (551,552,553)]
    q,trig=predict(dict(a,a=aa,b=(b+c)/2),op)
    p,l=frame(q,trig,a['g'],a['ctx'],activity if gate=='250' else a['rest'],cfg)
    k,v,s=candidate(p,trig,l,cfg,a['ctx'])
    if gate=='250':
        p,s=apply(p,s,activity,rule)
        k,v,s2=candidate(p,trig,l,cfg,a['ctx'])
        s=np.where(s<0,-abs(s2),s2)
    return p,k,v,s
def score(pred,group):
    mask=np.isin(parts,group)
    p,k,v,s=[r[mask] for r in pred]
    subset=[d for d,g in zip(ds,e['parts']) if g in group]
    r=evaluate(subset,k,v,s,cfg,True)
    r.update(metrics(p,{key:a[key][mask] for key in ('y','day')}))
    return r
def choose():
    table=[]
    for name in ['last2','mixed2','safety2','last6','mixed6','safety6']:
        for gate in ['240','250']:
            pred=compute(name,gate)
            r=score(pred,['dev'])
            merit=r['F1']-.1*np.log(r['PPL'])-.065*np.log(r['pause_PPL'])
            table.append(dict(name=name,gate=gate,merit=merit,**r))
    table.sort(key=lambda t:-t['merit'])
    save('validation',table)
    pick={k:table[0][k] for k in ('name','gate')}
    save('choice',pick)
    print('choice',pick)
    for x in table:print(x['name'],x['gate'],x['TP'],x['FP'],round(x['PPL'],4),round(x['pause_PPL'],4))
if 'choose' in sys.argv:choose()
if 'test' in sys.argv:
    choice=read(out/'choice.json')
    for tag,(name,gate) in {'240':('base','240'),'250':('base','250'),'260':(choice['name'],choice['gate'])}.items():
        pred=compute(name,gate)
        np.savez_compressed(out/f'predictions-{tag}.npz',p=pred[0],k=pred[1],v=pred[2],s=pred[3],parts=parts,y=a['y'],t=np.concatenate([d[3] for d in ds]))
        for label,g in [('focus',['test']),('control',['control']),('combined',['test','control','daily']),('all108',['train','dev','test'])]:
            r=score(pred,g)
            save(label+'-'+tag,r)
            if tag!='260' and label=='all108':
                ref=read(rest/f'focus-all-{tag}.json')
                assert r['events']==ref['events']
            if tag!='260' and label=='combined':
                ref=read(rest/f'full-{tag}.json')
                assert r['daily_FP']==ref['daily_FP']
            print(tag,label,*[round(r[key],4) if r[key]!=None else None for key in ['TP','FP','FN','daily_FP','F1','mAP','PPL','daily_PPL','daily_accuracy']])

