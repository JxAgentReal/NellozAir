"""Fused EMG classifier and separate causal trigger. Research reader, no Windows actions."""
from focus import *
from motion_features import motion_features
motion_dir=out/'motion'
class MotionFocus(Focus):
    def __init__(self):
        super().__init__()
        self.motion=dict(np.load(motion_dir/'current-head.npz'))
        self.params=json.loads((motion_dir/'policy.json').read_text())
        self.cal=json.loads((out/'ppl/policy.json').read_text())['main']
        action=self.params['confirm']
        assert action['augment']==action['intent_mix']==self.cal['past']==0
        self.det.policy['min_intent']=action['gate']
        self.posterior=None
    def likelihood(self,x,u):
        l=x[-9:].astype('f')
        s=u[-9:].astype('f')
        z=l[:,248:296].reshape(-1,8,6)
        b=s[:,36:92].reshape(-1,7,8)
        rel=np.c_[z.std(1),z.mean(1),np.ptp(z,axis=2),(z-z.mean(2,keepdims=True)).reshape(-1,48),(b-b.mean(2,keepdims=True)).reshape(-1,56)]
        a=neural(self.weights[0],np.c_[l,s,rel])
        h=np.c_[l[:,:120],l[:,248:392],s[:,:92],rel]
        t=.5*(neural(self.weights[1],h)+neural(self.weights[2],h))
        r=self.cal
        q=a.astype(float)*(1-r['lag'])+t.astype(float)*r['lag']
        q[13]+=r['bg']
        q=softmax(q/r['temperature'])
        w=self.motion
        ids=np.maximum(0,len(l)-1-w['lags'])
        extra=motion_features(l[ids],s[ids])
        v=np.clip((extra-w['mean'])/w['std'],-5,5)
        coef=act(layer(v,w,'encode.0'),w,'encode.1')
        inp=np.r_[coef.flatten(),coef[0]-coef[2]]
        logits=layer(act(layer(inp,w,'mix.1'),w,'mix.2'),w,'mix.5')[:14].astype(float)
        params=self.params['posterior']
        logits[13]+=params['bg']
        return q*(1-params['mix'])+params['mix']*softmax(logits/params['temp']),a,t
    def classify(self,x,u):
        # The old joint estimator is used only to propose the timing of an action.
        base=Stream.classify(self,x,u)
        self.posterior,a,t=self.likelihood(x,u)
        return softmax(.65*np.log(np.maximum(base,1e-10))+.35*(.5*a+.5*t))
    def feed(self,row):
        self.posterior=None
        rec=super().feed(row)
        if rec is not None and rec['gesture'] is not None:
            q=self.posterior
            k=int(np.argmax(q[:13]))
            rec['gesture']=self.det.p['classes'][k] if q[k]>=self.params['confirm']['min_conf'] else None
            rec['confidence']=float(q[k])
        return rec
if __name__=='__main__':
    reader=MotionFocus()
    for path in sys.argv[1:]:
        reader.reset()
        for row in map(json.loads,open(path,'rb')):
            result=reader.feed(row)
            if result and result['gesture']:print(json.dumps(result),flush=True)
