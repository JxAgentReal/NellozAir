"""One gate score and optional decision per 125ms. Process stream in chronological order."""
from intent import *
from collections import deque
def intention(name,s):
    if name.startswith('context_'):
        # A context veto, with a second low bar for instantaneous evidence.
        return np.minimum(s['context'],intention(name[8:],s)*2)
    if name in ('own','mined'):return s[name]
    return expit(.75*logit(np.clip(s['mined'],.001,.999))+.25*logit(np.clip(s[name],.001,.999)))
class Cascade:
    def __init__(self,params,config,policy):
        self.p=params;self.c=config;self.policy=policy
        self.reset()
    def reset(self):
        self.last=self.prev=self.smoothed=self.t=None
        self.block=-np.inf
        self.history=deque(maxlen=6)
    def step(self,seconds,score,classify,context=1.):
        if self.t is not None and (seconds-self.t>.18 or seconds<=self.t):self.reset()
        self.t=seconds
        # 1. Reject implausible commands before running the 14-way model.
        allowed=score>=self.policy['min_intent']
        if allowed:
            q=classify()
        else:
            q=np.zeros(14);q[13]=1
        # 2. Same class smoothing as historical Nelloz.
        alpha=self.c['alpha']
        self.smoothed=q.copy() if self.smoothed is None else q+alpha*(self.smoothed-q)
        if q.argmax() not in self.c['group'] and self.smoothed.argmax() not in self.c['group']:
            q=self.smoothed
        k=int(q.argmax()) if allowed else 13
        if self.last!=k:self.last=None
        ok=k!=13 and q[k]>=self.p['threshold'][k]
        if ok and 'context_limit' in self.policy:
            limit=self.policy['context_limit']
            cutoff=limit if k==10 else limit*self.policy['dynamic'] if k>=7 else limit*self.policy['static']
            ok=context>=cutoff
            if k==10 and self.policy.get('adaptive') and context>=.45 and q[k]>=.85:
                ok=True
        stable=self.prev==k
        self.prev=k if ok else None
        self.history.append(self.prev)
        if not ok or seconds<self.block or (self.p['release'] and self.last==k):return None
        # 3. Require the current hit plus causal agreement, never later samples.
        n=self.policy['votes']
        if self.policy.get('adaptive') and k!=10 and q[k]>=.70:n=1
        if n==1:
            if not (stable or q[k]>=self.c['fast'][k]):return None
        elif list(self.history)[-n-1:].count(k)<n:return None
        self.last=k;self.block=seconds+self.p['cooldown_s']
        return k
def replay(ds,probs,scores,det,keep=False,context=None):
    pos=0;mat=np.zeros((14,14),int)
    neg=bad=0;times=[];log=[];byday={}
    for d in ds:
        r,key,x,t,e,v,day=d[:7]
        det.reset();used=set();neg+=int((v&day).sum())
        if day.any():byday[key]=dict(seconds=int((v&day).sum())/8,fp=0)
        for i,s in enumerate(t):
            k=det.step(s,scores[pos+i],lambda:probs[pos+i],context[pos+i] if context is not None else 1.)
            if k is None or not v[i]:continue
            j=next((j for j,(a,c) in enumerate(e) if j not in used and 0<=s-a<=2.125),None)
            true=13
            if j is not None:
                used.add(j);a,true=e[j]
                if k==true:times.append((s-a)*1000)
            elif day[i]:
                bad+=1;byday[key]['fp']+=1
            mat[true,k]+=1
            if keep:log.append(dict(run=key,seconds=s,actual=true,predicted=k,intent=float(scores[pos+i]),everyday=bool(day[i])))
        for j,(s,c) in enumerate(e):
            if j not in used:
                mat[c,13]+=1
                if keep:log.append(dict(run=key,cue=s,actual=c,predicted=None))
        pos+=len(t)
    assert pos==len(probs)==len(scores)
    tp=int(mat.trace());fp=int(mat[:,:13].sum()-tp);fn=int(mat[:13].sum()-tp)
    cls={k:dict(hit=int(mat[j,j]),total=int(mat[j].sum()),FP=int(mat[:,j].sum()-mat[j,j])) for j,k in enumerate(det.p['classes'][:13])}
    return dict(TP=tp,FP=fp,FN=fn,F1=2*tp/(2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/(tp+fn),
        daily_seconds=neg/8,daily_FP=bad,daily_per_hour=bad*28800/neg if neg else None,per_class=cls,cue_to_hit_ms=np.percentile(times,[50,95]).tolist() if times else None,
        confusion=mat.tolist(),events=log,by_day=byday)
def policy(source='own',level=0,votes=1):
    return dict(source=source,min_intent=level,votes=votes)
def evaluate(tag,cases,keep=False):
    db=joblib.load(here/'cache.joblib')
    split=json.load(open(here/'nodaily_split.json')) if tag=='nodaily' else json.load(open(here/'splits.json'))[tag]
    ds=[db[k] for k in split['test']]
    del db
    probs=np.load(here/(tag+'.npy'))
    sc=dict(np.load(here/(tag+'_intent.npz')))
    if any(p['source'].startswith('context_') or 'context_limit' in p for p in cases):
        sc['context']=np.load(here/(tag+'_context.npy'))
    pp=joblib.load(root/'frozen67/personal-67.joblib')
    pars={k:pp[k] for k in ['classes','threshold','release','cooldown_s']}
    conf=pp['hybrid']
    if tag=='current':
        joblib.dump((pars,conf),here/'decision.joblib')
    del pp
    results=[]
    for pol in cases:
        gate=intention(pol['source'],sc)
        result=replay(ds,probs,gate,Cascade(pars,conf,pol),keep,sc.get('context'))
        results.append(dict(policy=pol,**result))
    return results
if __name__=='__main__':
    cases=[policy(votes=v) for v in [1,2,3,4]]+[policy(source,level,v) for source in ['own','mined','local_env','public_env'] for level in [.35,.50,.65,.8] for v in [1,2,3,4]]
    res=evaluate('dev',cases)
    (here/'validation.json').write_text(json.dumps(res,indent=2))
    base=res[0]
    # Choose only on historical development sessions. Require >= baseline TP - 3 and median cost <=375ms.
    def cost(r):
        return r['FP']+r['daily_FP']*2+1.25*r['FN']+r['cue_to_hit_ms'][0]/1000
    ok=[r for r in res if r['TP']>=base['TP']-3 and r['cue_to_hit_ms'][0]<=base['cue_to_hit_ms'][0]+375 and r['policy']['votes']>=2 and r['policy']['min_intent']>0]
    for r in [base]+sorted(ok,key=cost)[:8]:
        print(r['policy'],r['TP'],r['FP'],r['daily_FP'],r['cue_to_hit_ms'][0],round(r['F1'],3))
    if ok:
        (here/'locked.json').write_text(json.dumps(min(ok,key=cost)['policy'],indent=2))
