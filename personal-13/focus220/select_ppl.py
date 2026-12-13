"""Calibrate class likelihoods and causal time pooling exclusively on the historical development partition."""
from score import *
import itertools
folder=out/'ppl'
sp.update(json.loads((folder/'splits.json').read_text()))
def inputs(tag):
    src=folder if tag=='dev' else out
    a,b,c=[np.load(src/(tag+suffix+'.npy')).astype(float) for suffix in ['_net0_551','_net1_552','_net1_553']]
    if tag=='dev':
        if not db: db.update(joblib.load(here/'cache.joblib'))
        ds=[db[k] for k in sp[tag]['test']]
        y=np.concatenate([d[9] for d in ds])
        g=np.load(here/(tag+'_intent.npz'))['mined']
        ctx=np.load(here/(tag+'_context.npy'))
        base=np.load(here/(tag+'.npy'))
        pack=(ds,y,None,base,g,ctx,None)
    else:pack=load(tag)
    history=np.concatenate([np.maximum(0,np.arange(len(d[3]))[:,None]-np.arange(6)) for d in pack[0]])
    offset=np.repeat(np.cumsum([0]+[len(d[3]) for d in pack[0][:-1]]),[len(d[3]) for d in pack[0]])
    history+=offset[:,None]
    assert np.array_equal(history[:,0],np.arange(len(a)))
    return pack,history,a,(b+c)/2
def instant(a,h,opt):
    z=a*(1-opt['lag'])+h*opt['lag']
    z[:,13]+=opt['bg']
    return softmax(z/opt['temperature'],axis=1)
def combine(q,hist,opt):
    w=opt['past']
    if not w:return q
    return (1-w)*q+w*q[hist[:,1:opt['span']+1]].mean(axis=1)
def calibrated(data,opt):
    p,h,a,b=data
    return combine(instant(a,b,opt),h,opt)
def dev_search(data):
    pack,h,a,b=data
    ds,y,_,base,g,ctx,_=pack
    ok=y>=0
    day=np.concatenate([d[6] for d in ds])
    rest=(y==13)&~day
    act=(y>=0)&(y<13)
    rows=[]
    for lag,temp,bg in itertools.product([.25,.5,.75,1.],[.95,1.1,1.25,1.4,1.55],[-1.,-.7,-.35,0,.35]):
        params=dict(lag=lag,temperature=temp,bg=bg)
        q=instant(a,b,params)
        for past,span in [(0,0)]+list(itertools.product([.2,.4,.6],[1,2,3,4,5])):
            opt=dict(**params,past=past,span=span)
            p=combine(q,h,opt)
            loss=-np.log(p[np.arange(len(y)),y])
            nll=np.bincount(y[act],loss[act])/np.bincount(y[act])
            # All classes have the same weight. Guard against worsening the no-gesture class.
            metric=nll.mean()+.18*nll.max()+.5*np.maximum(nll-np.log(3.5),0).mean()+.22*loss[rest].mean()+.40*loss[day].mean()
            rows.append(dict(config=opt,loss=metric,maxPPL=np.exp(nll.max()),PPL=np.exp(loss[act].mean()),rest=np.exp(loss[rest].mean()),daily=np.exp(loss[day].mean()),under=int((nll<np.log(3.5)).sum())))
    save('ppl/grid.json',rows)
    # A matched unpooled control, and a single global setting for every class.
    best=min(rows,key=lambda a:a['loss'])
    raw=min([a for a in rows if not a['config']['past']],key=lambda a:a['loss'])
    print('chosen',best,'control',raw,flush=True)
    opt=best['config']
    p=calibrated(data,opt)
    choices=[]
    for gate in [.25,.30,.35,.40,.45,.50,.55,.60,.65]:
        r=report(pack,p,gate,False)
        choices.append(dict(gate=gate,TP=r['TP'],FP=r['FP'],daily_FP=r['daily_FP'],F1=r['gesture_F1'],cost=r['F1']-.012*r['daily_FP']))
    save('ppl/confirmation.json',choices)
    chosen=max([c for c in choices if c['daily_FP']<=2] or choices,key=lambda a:a['cost'])
    print('trigger',chosen)
    save('ppl/policy.json',dict(main=dict(**opt,gate=chosen['gate']),instant=dict(**raw['config'],gate=.35),previous_calibration=dict(lag=.5,bg=-.35,temperature=1.15,past=0,span=0,gate=.55)))
def evaluate(tag,data):
    policy=json.load(open(folder/'policy.json'))
    results={}
    pack,h,a,b=data
    for name,opt in policy.items():
        p=calibrated(data,opt)
        r=report(pack,p,opt['gate'],True)
        r['maxPPL']=max(r['per_class_ppl'].values())
        r['under35']=sum(x<3.5 for x in r['per_class_ppl'].values())
        results[name]=r
        print(tag,name,concise(r),round(r['window_accuracy'],4),r['under35'],round(r['maxPPL'],4),'with rest',round(r['PPL_with_rest'],3),flush=True)
        if name=='main':
            np.savez_compressed(folder/(tag+'-scores.npz'),calibrated=p,labels=pack[1],day=np.concatenate([d[6] for d in pack[0]]),
              runs=np.concatenate([np.repeat(d[1],len(d[3])) for d in pack[0]]))
            print({k:round(v,3) for k,v in r['per_class_ppl'].items()})
    save('ppl/'+tag+'.json',results)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        data=inputs(tag)
        if tag=='dev':dev_search(data)
        evaluate(tag,data)
