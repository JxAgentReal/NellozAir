from pathlib import Path
import numpy as np
import joblib
def base(x):
    z=x.reshape(-1,256,8).astype(float)
    z-=z.mean(axis=1,keepdims=True)
    s=np.log1p(z.std(axis=1))
    v=np.log1p(np.diff(z,axis=1).std(axis=1))
    c=z.transpose(0,2,1)@z/256
    d=np.sqrt(np.diagonal(c,axis1=1,axis2=2)+1)
    r=(c/d[:,:,None]/d[:,None,:])[:,*np.triu_indices(8,1)]
    a=np.column_stack([s,v,v-s,s-s.mean(axis=1,keepdims=True),r])
    w=np.lib.stride_tricks.sliding_window_view(a,12,axis=0)
    return np.column_stack([w.mean(2),w.std(2),w[:,:32].max(2),w[:,:32].reshape(len(w),32,3,4).mean(3).reshape(len(w),-1)])


def both(x):
    a=base(x)
    z=x.reshape(-1,256,8).astype(float)
    z-=np.median(z,axis=1,keepdims=True)
    # Winsorize transient electrode spikes within each completed block.
    cap=np.maximum(4,5*np.median(abs(z),axis=1,keepdims=True))
    z=np.clip(z,-cap,cap)
    r=base(z.reshape(-1,8))
    s=np.log1p(np.mean(abs(z),axis=1))
    v=np.log1p(np.mean(abs(np.diff(z,axis=1)),axis=1))
    f=np.c_[s,s-s.mean(1,keepdims=True),v-s]
    w=np.lib.stride_tricks.sliding_window_view(f,12,axis=0)
    seq=w.reshape(len(w),24,6,2).mean(3)
    temporal=np.c_[seq.reshape(len(w),-1),np.diff(seq,axis=2).reshape(len(w),-1),w.argmax(2)]
    assert a.shape[1]==248
    return np.c_[a,r,temporal]

class Detector:
    """Feed 3072 consecutive samples by 8 channels every 256 samples. Reset at gaps."""
    def __init__(self):
        self.params=joblib.load(Path(__file__).with_name('adaptive.joblib'))
        for m in self.params['models']:
            if hasattr(m,'n_jobs'):m.n_jobs=1
        self.reset()
    def reset(self):
        self.last=self.prev=None
        self.block=-np.inf
    def step(self,window,seconds):
        a=np.asarray(window)
        if a.shape!=(3072,8):raise ValueError('Expected 3072 x 8')
        x=both(a)[:,248:]
        p=self.params
        q=np.average([m.predict_proba(x)[0] for m in p['models']],axis=0,weights=p['weights'])
        return self.decide(q,seconds)
    def decide(self,q,seconds):
        p=self.params
        k=int(np.argmax(q))
        if self.last!=k:self.last=None
        good=k!=13 and q[k]>=p['threshold'][k]
        stable=self.prev==k
        self.prev=k if good else None
        if good and (stable or q[k]>=p['fast']) and seconds>=self.block and (not p['release'] or self.last!=k):
            self.last=k
            self.block=seconds+p['cooldown_s']
            return p['classes'][k]
