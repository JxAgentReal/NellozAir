"""Shared causal confirmation, used unchanged in the isolated benchmark and live worker."""
import numpy as np
from collections import deque
def frame(q,trig,gate,context,activity,params):
    # All arguments are current measurements. Q preserves relative class evidence.
    a=params['activity_mix']
    context=np.asarray(context)
    level=a[0]*gate+a[1]*context+a[2]*activity+a[3]*(1-trig[...,13])
    # Suppress the 13 gesture probabilities only in low-evidence windows.
    p=q.copy()
    if 'boost' in params:
        p[...,13]*=np.exp(params['boost']*np.clip(1.-level/params['neutral'],0.,1.))
        p/=p.sum(axis=-1,keepdims=True)
    else:
        p[...,:13]*=np.minimum(1.,level/params['neutral'])[...,None]
        p[...,13]=1-p[...,:13].sum(-1)
    return p,level
def candidate(p,trig,level,params,context=None):
    x=trig[...,:13]*params['classic']+p[...,:13]*(1.-params['classic'])
    k=np.argmax(x,axis=-1)
    v=np.max(x,axis=-1)
    score=v*.60+level*.40
    if 'verify' in params:
        score=np.where(level<params['verify'],score*.5,score)
    if 'independent' in params:
        # A veto applies to the trigger only, not the history or posterior.
        prior=np.take_along_axis(trig,k[...,None],axis=-1)[...,0]
        cutoff=np.where(k==10,.80,np.where((k==9)|(k==7)|(k==0),params['risk'],.0))
        allow=(context>=cutoff)&(prior>=params['independent'])&(level>=params['evidence'])
        score=np.where(allow,score,-score)
    return k, v, score
class Confirm:
    def __init__(self,params):
        self.rules=params
        self.reset()
    def reset(self):
        self.last_time=self.locked=None
        self.release=0
        self.block=-1e30
        self.history=deque(maxlen=5)
    def step(self,ts,pose,confidence,value):
        if self.last_time is not None and (ts-self.last_time>.19 or ts<=self.last_time):
            self.reset()
        self.last_time=ts
        r=self.rules
        if confidence<.34 or pose!=self.locked:
            self.release+=1
            if self.release>=3:self.locked=None
        else:self.release=0
        if confidence<.28:
            self.history.clear()
            return None
        if self.history and self.history[-1][0]!=pose:
            self.history.clear()
        self.history.append((pose,abs(value)))
        if value<0:return None
        if ts<self.block or self.locked==pose:return None
        tap=pose in (7,8,9)
        n=r.get('tap_votes',r['votes']) if tap else r['votes']
        if r.get('grace') and self.locked is not None and pose!=self.locked:return None
        if len(self.history)<n:return None
        tail=[item[1] for item in list(self.history)[-n:]]
        support=.7*sum(tail)/n+.3*min(tail)
        threshold=r.get('tap_threshold',r['threshold']) if tap else r['threshold']
        if support<threshold or value<threshold-.12:return None
        self.locked=pose
        self.release=0
        self.block=ts+r.get('cooldown',1.70)
        return pose
