"""Offline streaming detector. Never injects Windows events. Input: studio *.samples.jsonl."""
from cascade import *
from context import features
sys.path[:0]=[str(root/k) for k in ('next69','frozen67','grip68')]
from short import short
from detector import both
from memory import spatial
from scipy.special import softmax
class Stream:
    def __init__(self,mode='rapid'):
        if mode not in ('rapid','primary','adaptive','strict','targeted','conservative'):raise ValueError(mode)
        self.policy=json.load(open(here/'variants.json'))[mode]
        src=root/'round100/full100.joblib'
        if sha(src)!=json.load(open(here/'splits.json'))['current']['sha256']:raise ValueError('Checkpoint mismatch')
        self.model=joblib.load(src)
        self.gate=joblib.load(here/'mined.joblib')
        self.verifier=joblib.load(here/'context.joblib')
        self.det=Cascade(*joblib.load(here/'decision.joblib'),self.policy)
        self.reset()
    def reset(self):
        self.det.reset()
        self.blocks=deque(maxlen=192)
        self.x=deque(maxlen=17);self.u=deque(maxlen=17)
        self.prev=None;self.n=0
    def classify(self,x,u):
        m=self.model
        p={'base':np.mean([clf.predict_proba(x[-1:])[0] for clf in m['base']],axis=0),
           'tree':m['models']['tree'].predict_proba(spatial((x,u),'all')[-1:])[0],
           'lda':m['models']['lda'].predict_proba(u[-1:])[0]}
        z=sum(w*np.log(np.maximum(1e-5,p[k])) for k,w in m['config']['weights'].items())
        z[13]+=m['config']['bias']
        return softmax(z)
    def feed(self,row):
        seq=row['sequence'];clock=row['band_timestamp_us']
        if self.prev and (seq!=self.prev[0]+1 or abs(clock-self.prev[1]-7812.5)>2500):self.reset()
        self.prev=(seq,clock)
        self.blocks.append(row['samples']);self.n+=1
        if self.n<192 or self.n%16:return None
        begin=time.perf_counter()
        raw=np.array(self.blocks,dtype='u2').reshape(3072,8)
        self.x.append(both(raw)[0,248:])
        self.u.append(short(raw[-1024:])[0])
        x=np.stack(self.x);u=np.stack(self.u)
        xf=x.astype('f');uf=u.astype('f')
        s=self.gate.predict_proba(pattern(xf[-1:],uf[-1:]))[0,1]
        ctx=self.verifier.predict_proba(features(xf,uf)[-1:])[0,1] if len(self.x)>=17 else 1.
        t=(clock+7812.5)/1e6
        k=self.det.step(t,s,lambda:self.classify(x,u),ctx)
        return dict(t=t,gesture=None if k is None else self.det.p['classes'][k],intent=s,context=ctx,compute_ms=(time.perf_counter()-begin)*1000)
if __name__=='__main__':
    stream=Stream(sys.argv[2] if len(sys.argv)>2 else 'rapid')
    with open(sys.argv[1],'rb') as f:
        for line in f:
            a=stream.feed(json.loads(line))
            if a and a['gesture']:print(json.dumps(a),flush=True)
