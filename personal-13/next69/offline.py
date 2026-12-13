"""One decision every 256 samples. Offline only. No desktop, Bluetooth or training imports."""
from pathlib import Path
import os,sys,hashlib
from collections import deque
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root.parent/k) for k in ('grip68','frozen67')]
from worker import Frozen,np,joblib
from detector import both
from short import short
from memory import spatial
from scipy.special import softmax
class Recognizer:
    def __init__(self,tag='full69'):
        path=root/(tag+'.joblib')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=(root/(tag+'.sha256')).read_text().strip():raise ValueError('checksum')
        self.obj=joblib.load(path)
        self.det=Frozen()
        self.reset()
    def reset(self):
        self.det.reset(); self.history=deque(maxlen=9);self.prev=None
    def step(self,window,t):
        if window.shape!=(3072,8):raise ValueError('Expected 3072 x 8 at 2048 Hz')
        if self.prev is not None and abs((t-self.prev)-.125)>.01:self.reset()
        self.prev=t
        x=both(window)[:,248:];s=short(window[-1024:])
        self.history.append(s)
        a=spatial((x,np.vstack(self.history)),'all')[-1:]
        tab={'base':np.mean([m.predict_proba(x)[0] for m in self.obj['base']],axis=0),
             'tree':self.obj['models']['tree'].predict_proba(a)[0],
             'lda':self.obj['models']['lda'].predict_proba(s)[0]}
        c=self.obj['config']
        logits=sum(w*np.log(np.maximum(1e-5,tab[k])) for k,w in c['weights'].items())
        logits[13]+=c['bias']
        q=softmax(logits)
        return self.det.decide(q,t),q
if __name__=='__main__':
    import json,time
    rawroot=(Path(__file__).resolve().parents[2]/'local/training/gestures13/train').parent/'continuation'
    meta=json.load(open(root/'quality.json'));ds,s=joblib.load(root/'new.joblib')
    pred=np.load(root/'predictions.npz')
    timing=[];errors=[]
    rec=Recognizer('candidate69')
    for r,key,x,t,e,v,d in ds:
        if not e:continue
        run,part=key.split('-')
        info=next(a for a in meta['documents'] if a['run']==run)
        path=rawroot/info['stream']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==info['stream_sha256']
        raw=np.array([json.loads(l)['samples'] for l in path.open('rb')],dtype='u2')
        offset=([0]+info['breaks'])[int(part)]
        raw=raw[offset:].reshape(-1,8)
        expected=pred['candidate'][pred['key']==key]
        rec.reset()
        for i in sorted(set(range(min(15,len(t))))|set(range(max(0,len(t)-12),len(t)))):
            if i>=15 and i<len(t)-4 and len(t)>27:
                rec.step(raw[i*256:i*256+3072],t[i]);continue
            start=time.perf_counter()
            label,q=rec.step(raw[i*256:i*256+3072],t[i])
            timing.append(1000*(time.perf_counter()-start))
            errors.append(np.max(np.abs(q-expected[i])))
    assert max(errors)<1e-7,max(errors)
    rec=Recognizer()
    rec.step(raw[:3072],t[0])
    report=dict(sampled_steps=len(timing),max_absolute_error=max(errors),candidate_compute_ms_p50_p95=np.percentile(timing,[50,95]).tolist(),full_refit_smoke=True)
    (root/'verify.json').write_text(json.dumps(report,indent=2))
    print(report)
