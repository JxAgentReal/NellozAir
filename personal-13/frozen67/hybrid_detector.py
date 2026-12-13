"""One causal decision per 256 samples. Reset at gaps or session changes."""
from detector import Detector, np, Path, joblib
import json

class HybridDetector(Detector):
    def __init__(self):
        super().__init__()
        self.config=json.loads(Path(__file__).with_name('hybrid_config.json').read_text())
    def reset(self):
        super().reset()
        self.smooth=None
    def decide(self,q,seconds):
        c=self.config
        alpha=c['alpha']
        self.smooth=q.copy() if self.smooth is None else q+alpha*(self.smooth-q)
        if q.argmax() not in c['group'] and self.smooth.argmax() not in c['group']:
            q=self.smooth
        k=int(q.argmax())
        self.params['fast']=c['fast'][k]
        return super().decide(q,seconds)

if __name__=='__main__':
    root=Path(__file__).parent
    best=json.loads((root/'hybrid_report.json').read_text())['cv_new']
    assert best['weights']==[1,1,0,0,0,0]
    (root/'hybrid_config.json').write_text(json.dumps({k:best[k] for k in ['alpha','group','fast','threshold']},indent=2))
    det=HybridDetector()
    assert np.allclose(best['threshold'],det.params['threshold'])
    ds=joblib.load(root/'data.joblib')[1]
    result=[]
    for _,key,x,t,events,valid,daily in ds:
        det.reset()
        for q,ti,v in zip(np.mean([m.predict_proba(x) for m in det.params['models']],axis=0),t,valid):
            label=det.decide(q,ti)
            if label and v:result.append((key,float(ti),det.params['classes'].index(label)))
    assert result==[(k,t,j) for _,k,t,j,*a in json.loads((root/'historical-hybrid.json').read_text())]
    print('Replay matched',len(result))
