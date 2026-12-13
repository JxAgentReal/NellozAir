"""Paired second study. Fit the operating policy on dev, lock it, compare all historical splits once."""
from select_ppl import *
dest=out/'motion'
def unpack(tag):
    data=inputs(tag)
    pack,h,a,b=data
    p=calibrated(data,json.load(open(folder/'policy.json'))['main'])
    z=np.load(dest/(tag+'.npy')).astype('d')
    classic=probs((*pack[:6],(a+b)/2),fixed)
    return pack,h,a,b,p,z,classic
def fuse(data,par):
    pack,h,a,b,p,z,classic=data
    other=z[:,:14].copy()
    other[:,13]+=par['bg']
    aux=softmax(other/par['temp'],axis=1)
    w=par['mix']
    q=(1-w)*p+w*aux
    return q
def grid(data):
    pack,h,a,b,orig,z,classic=data
    y=pack[1]
    sel=(y>=0)&(y<13)
    day=np.concatenate([d[6] for d in pack[0]])
    rest=(y==13)&~day
    options=[]
    for mix,bg,tmp in itertools.product([0.,.1,.2,.3,.4,.5,.65],[-1.25,-.75,-.25,0,.5],[1.,1.25,1.5]):
        par=dict(mix=mix,bg=bg,temp=tmp)
        q=fuse(data,par)
        loss=-np.log(q[np.arange(len(y)),y])
        nll=np.bincount(y[sel],loss[sel])/np.bincount(y[sel])
        obj=nll.mean()+.16*nll.max()+.35*np.maximum(nll-np.log(3.5),0).mean()+.25*loss[rest].mean()+.45*loss[day].mean()
        options.append(dict(par=par,risk=obj,ppl=np.exp(loss[sel].mean()),worst=np.exp(nll.max()),daily=np.exp(loss[day].mean()),rest=np.exp(loss[rest].mean())))
    save('motion/grid.json',options)
    return min(options,key=lambda c:c['risk'])
class Propose:
    def __init__(self,probabilities,proposals,gate,ctx,params):
        self.p=pars
        self.planner=Cascade(pars,cfg,dict(pol,min_intent=params['gate']))
        self.q=probabilities;self.proposals=proposals
        self.g=gate;self.ctx=ctx
        self.opt=params;self.idx=-1
    def reset(self):
        self.planner.reset()
    def step(self,t,*_):
        self.idx+=1;i=self.idx
        k=self.planner.step(t,self.g[i],lambda:self.proposals[i],self.ctx[i])
        if k is None:return None
        # The final class always comes from the calibrated head at the accepted trigger.
        q=self.q[i,:13]
        j=int(np.argmax(q))
        if q[j]<self.opt['min_conf']:return None
        return j
def action_inputs(data,q,opt):
    pack,h,a,b,p,z,classic=data
    ds,y,_,base,g,ctx,_=pack
    evidence=expit(z[:,14]*.65+z[:,15]*.35)
    strength=opt['augment']
    proposals=(1-strength)*classic+strength*q
    score=g*(1-opt['intent_mix'])+opt['intent_mix']*evidence
    # When a gate rejects a tick, no future proposal can use that tick as a positive vote.
    return proposals,score,ctx
def execute(data,q,op,full=False,calcs=None):
    pack=data[0]
    proposals,g,ctx=action_inputs(data,q,op)
    det=Propose(q,proposals,g,ctx,op)
    res=replay(pack[0],q,g,det,full,ctx)
    assert det.idx+1==len(q)
    res['gesture_F1']=2*res['TP']/(2*res['TP']+res['FN']+res['FP']-res['daily_FP'])
    if full:
        for k in ('PPL','PPL_with_rest','daily_PPL','per_class_ppl','AP','mAP','window_accuracy','window_count'):
            res[k]=calcs[k]
        for j,k in enumerate(names):
            cl=res['per_class'][k]
            cl.update({r:calcs['per_class'][k][r] for r in ['windows','correct_windows','window_accuracy','PPL']})
            cl['hit_rate']=cl['hit']/cl['total'] if cl['total'] else None
            cl['FP_gesture_stream']=cl['FP']-sum(e.get('everyday',False) and e['predicted']==j for e in res['events'])
    return res
def decide(data,q):
    cases=[]
    for aug,im,gate,conf in itertools.product([0.,.15,.3],[0.,.12,.25],[.30,.35,.40,.45],[.0,.3,.45]):
        op=dict(augment=aug,intent_mix=im,gate=gate,min_conf=conf)
        r=execute(data,q,op)
        value=r['F1']-.012*r['daily_FP']-.00002*r['cue_to_hit_ms'][0]-.008*aug-.006*im
        cases.append(dict(options=op,merit=value,**{k:r[k] for k in ['TP','FP','FN','daily_FP','F1','gesture_F1']}))
    save('motion/trigger_grid.json',cases)
    baseline=[v for v in cases if v['options']==dict(augment=0.,intent_mix=0.,gate=.35,min_conf=0.)][0]
    subset=[v for v in cases if v['daily_FP']<=min(2,baseline['daily_FP']) and v['TP']>=baseline['TP']-1]
    return max(subset or cases,key=lambda v:v['merit'])
def test(tag):
    data=unpack(tag)
    if tag=='dev':
        best=grid(data)
        policy=decide(data,fuse(data,best['par']))
        print(best,policy,flush=True)
        save('motion/policy.json',dict(posterior=best['par'],confirm=policy['options'],conservative=dict(augment=0.,intent_mix=0.,gate=.35,min_conf=0.)))
    policy=json.load(open(dest/'policy.json'))
    q=fuse(data,policy['posterior'])
    pack=data[0]
    y=pack[1]
    calcs=report(pack,q,.35,True)
    save('motion/'+tag+'-alone.json',calcs)
    for k in ('confirm','conservative'):
        res=execute(data,q,policy[k],True,calcs)
        print(tag,k,concise(res),round(res['window_accuracy'],4),round(max(res['per_class_ppl'].values()),3),res['daily_PPL'],flush=True)
        save('motion/'+tag+'-'+k+'.json',res)
    print({k:round(p,3) for k,p in res['per_class_ppl'].items()})
    np.savez_compressed(dest/(tag+'-scores.npz'),posterior=q,trigger=data[-1],labels=y,t=np.concatenate([d[3] for d in pack[0]]),day=np.concatenate([d[6] for d in pack[0]]),runs=np.concatenate([np.repeat(d[1],len(d[3])) for d in pack[0]]))
if __name__=='__main__':
    for t in sys.argv[1:]:test(t)
