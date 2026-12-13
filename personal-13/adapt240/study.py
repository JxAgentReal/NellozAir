from pathlib import Path
import sys,os,itertools,json,joblib
out=Path(__file__).resolve().parent
src=out.parent/'command230'
sys.path[:0]=[str(src),str(out.parent/'focus220')]
from compare import evaluate,metrics,candidate,frame,classes,np
from calibration import transform,softmax
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=1)
read=lambda path:json.loads(path.read_bytes())
def save(k,v):(out/(k+'.json')).write_text(json.dumps(v,indent=2,allow_nan=False))
sp=read(out/'splits.json')
split=read(out/'manifest.json')['partition']
db=joblib.load(out/'baseline.joblib')
streams=joblib.load(out/'streams.joblib')
cfg=read(src/'policy-gate.json')
weights=read(out.parent/'focus220/motion/calibration.json')['weights']
def fetch(tag,group):
    ids=sp[tag]['test']
    if tag in ('nodaily','transfer'):
        batch=dict(np.load(src/(tag+'.npz')))
        batch['rest']=np.load(src/(tag+'-rest.npy'))
        ds=joblib.load(src/(tag+'-streams.joblib'))
        assert [x[1] for x in ds]==ids
    else:
        ds=[streams[k] for k in ids]
        batch={j:np.concatenate([db[k][j] for k in ids]) for j in db[ids[0]]}
    a,b,c=[np.load(out/f'{tag}_net{kind}_{seed}.npy').astype('d') for kind,seed in [(0,551),(1,552),(1,553)]]
    batch.update(a=a,b=(b+c)/2,z=np.load(out/'motion'/(tag+'.npy')).astype('d'))
    assert len(a)==len(batch['y'])
    use=[k in split[group] if group in split else True for k in ids]
    mask=np.repeat(use,[len(d[3]) for d in ds])
    return [d for flag,d in zip(use,ds) if flag],{j:x[mask] for j,x in batch.items()}
def predict(batch,opt):
    if opt is None:return batch['q'],batch['trig']
    a,b,z=batch['a'],batch['b'],batch['z'][:,:14].copy()
    main=a*(1-opt['lag'])+b*opt['lag']
    main[:,13]+=opt['bg']
    z[:,13]-=1.25
    q=softmax(main/opt['temperature'],axis=1)*(1-opt['motion'])+opt['motion']*softmax(z/1.25,axis=1)
    q=transform(q,batch['g'],batch['ctx'],weights)
    t=opt['teacher']
    mix=opt['base']
    trig=softmax(mix*np.log(np.maximum(batch['base'],1e-10))+(1-mix)*.5*(a+b),axis=1)
    return (1-t)*q+t*batch['q'],trig
def run(ds,x,opt,detail=False,file=None):
    q,trig=predict(x,opt)
    p,l=frame(q,trig,x['g'],x['ctx'],x['rest'],cfg)
    k,v,s=candidate(p,trig,l,cfg,x['ctx'])
    r=evaluate(ds,k,v,s,cfg,detail)
    if detail:
        r.update(metrics(p,x))
        if file:
            save(file,r)
            np.savez_compressed(out/(file+'.npz'),p=p,k=k,v=v,s=s,level=l,y=x['y'],times=np.concatenate([d[3] for d in ds]),keys=[d[1] for d in ds],lens=[len(d[3]) for d in ds])
    else:
        y=x['y'];mask=(y>=0)&(y<13);neg=y==13
        r['loss']=-np.log(p[mask,y[mask]].clip(1.e-10)).mean()
        r['pause_loss']=-np.log(p[neg,13].clip(1.e-10)).mean()
        r['merit']=r['F1']-.12*r['loss']-.060*r['pause_loss']-.00002*r['cue_to_hit_ms'][0]
    return r
fixed=dict(lag=.25,motion=.2,temperature=1.25,teacher=0.,bg=-1.,base=.65)
def select():
    ds,x=fetch('pilot','dev')
    grid=[]
    for lag,m,temp,teacher,bg,mix in itertools.product([.25,.55],[.2,.4],[1.,1.25,1.5],[0.,.20],[-1.,-.35,.25],[.65,.45,.25]):
        op=dict(lag=lag,motion=m,temperature=temp,teacher=teacher,bg=bg,base=mix)
        r=run(ds,x,op)
        grid.append(dict(op=op,**r))
    grid.sort(key=lambda t:-t['merit'])
    save('dev-options',grid)
    save('policy',grid[0]['op'])
    print('selected',grid[0],flush=True)
def compare(tag,group):
    ds,x=fetch(tag,group)
    for name,opt in [('230',None),('refit',fixed),('240',read(out/'policy.json'))]:
        r=run(ds,x,opt,True,group+'-'+name)
        print(group,name,*(round(r[k],4) for k in ['TP','FP','FN','daily_FP','F1','PPL','pause_accuracy','window_accuracy','mAP']),round(max(r['per_class_ppl'].values()),3),round(r['cue_to_hit_ms'][0]),flush=True)
        if group in ('full','nodaily','transfer') and name=='230':
            ref=read(src/(('current' if group=='full' else group)+'-comparison.json'))['new']
            assert all(ref[j]==r[j] for j in ['TP','FP','FN','daily_FP']) and abs(ref['PPL']-r['PPL'])<1e-5
if __name__=='__main__':
    if 'select' in sys.argv:select()
    for group in sys.argv[1:]:
        if group!='select':compare('pilot' if group in split else group,group)

