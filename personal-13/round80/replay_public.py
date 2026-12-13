"""Standalone CPU recognizer for recorded 2048 Hz EMG. Never dispatches OS commands."""
from pathlib import Path
import hashlib,sys,os,json
from collections import deque
out=Path(__file__).resolve().parent
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
sys.path[:0]=[str(out.parent/p) for p in ('grip68','frozen67','next69')]
from worker import Frozen,np,joblib
from detector import both
from short import short
from memory import spatial
from envelope import personal
from scipy.special import softmax
def load(stem):
    file=out/(stem+'.joblib')
    digest=hashlib.sha256(file.read_bytes()).hexdigest()
    assert digest==file.with_suffix('.sha256').read_text().strip()
    return joblib.load(file),digest
class PublicRecognizer:
    def __init__(self,version='plus20'):
        self.base,sha=load(version)
        self.head,_=load(version+'-joint-public')
        assert self.head['base_sha']==sha
        self.det=Frozen()
        self.reset()
    def reset(self):
        self.det.reset();self.short=deque(maxlen=9);self.hist=deque(maxlen=5);self.last=None
    def step(self,window,t):
        if window.shape!=(3072,8):raise ValueError('Expected 3072 x 8')
        if self.last is not None and abs((t-self.last)-.125)>.01:self.reset()
        self.last=t
        x=both(window)[:,248:]
        f=short(window[-1024:])
        self.short.append(f)
        spec=spatial((x,np.vstack(self.short)),'all')[-1:]
        tab={'base':np.mean([m.predict_proba(x)[0] for m in self.base['base']],axis=0),
             'tree':self.base['models']['tree'].predict_proba(spec)[0],
             'lda':self.base['models']['lda'].predict_proba(f)[0]}
        cfg=self.base['config']
        logits=sum(w*np.log(np.maximum(1e-5,tab[k])) for k,w in cfg['weights'].items())
        logits[13]+=cfg['bias']
        self.hist.append(self.head['tree'].predict_proba(personal(window[-1024:]))[0])
        h=list(self.hist);u=.5*h[-1]+.3*h[max(0,len(h)-3)]+.2*h[0]
        q=softmax(np.log(np.maximum(1e-12,softmax(logits)))+self.head['weight']*np.log(.1+.9*u/self.head['prior']))
        return self.det.decide(q,t),q
if __name__=='__main__':
    root=(Path(__file__).resolve().parents[2]/'local/training/gestures13/train').parent/'check'
    obj=PublicRecognizer()
    pred=np.load(out/'plus20-joint.npz')
    docs=json.load(open(out/'manifest.json'))['documents']
    test=next(d for d in docs if d['group']=='check' and not d['breaks'] and d['round']==10)
    path=root/test['stream']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==test['raw_sha256']
    raw=np.array([json.loads(l)['samples'] for l in path.open('rb')],dtype=np.uint16).reshape(-1,8)
    mask=pred['stream']==Path(test['name']).stem+'-0'
    y=pred['public'][mask]
    times=pred['t'][mask]
    errors=[]
    for i,t in enumerate(times[:32]):
        _,p=obj.step(raw[i*256:i*256+3072],t)
        errors.append(np.max(np.abs(p-y[i])))
    assert len(errors)==32 and max(errors)<1e-7
    report=dict(method='32 consecutive causal steps vs batched posterior for same untrained check stream',stream=test['stream'],steps=len(errors),error=max(errors))
    (out/'verified.json').write_text(json.dumps(report,indent=2))
    print(report)
