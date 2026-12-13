"""Use step(window, seconds) every 256 samples. Reset at gaps or session changes."""
import sys,time,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'refine'))
from hybrid_detector import HybridDetector,np,joblib
class PersonalDetector(HybridDetector):
    def __init__(self):
        self.params=joblib.load(here/'personal-67.joblib')
        self.config=self.params['hybrid']
        for m in self.params['models']:
            if hasattr(m,'n_jobs'):m.n_jobs=1
        self.reset()

if __name__=='__main__':
    det=PersonalDetector()
    root=Path(sys.argv[1]).parent/'check'
    ref=json.load(open(here.parent/'update28'/'report.json'))['held_out']
    observed=[];cost=[]
    for key in ref:
        det.reset()
        doc=json.loads((root/(key+'.json')).read_text())
        rows=[json.loads(line) for line in (root/doc['stream']).open('rb')]
        x=np.array([r['samples'] for r in rows]).reshape(-1,8)
        for i in range(3072,len(x)+1,256):
            ts=(rows[i//16-1]['band_timestamp_us']+7812.5)/1e6
            tick=time.perf_counter()
            command=det.step(x[i-3072:i],ts)
            cost.append((time.perf_counter()-tick)*1000)
            if command:observed.append((key,ts,command))
    expected=json.load(open(here/'historical-events.json'))
    replay=sorted((key,t,det.params['classes'][k]) for key,t,actual,k,q in expected)
    batch=np.load(here/'historical.npz')
    def eligible(e):
        k,t,_=e
        i=np.argmin(abs(batch[k][:,0]-t))
        assert abs(batch[k][i,0]-t)<.00001
        return bool(batch[k][i,1])
    out=dict(steps=len(cost),cpu_wall_ms_p50_p95_p99=np.percentile(cost,[50,95,99]).tolist(),batch_matches_sorted=sorted(filter(eligible,observed))==replay,excluded=[e for e in observed if not eligible(e)],observed=observed)
    (here/'runtime.json').write_text(json.dumps(out,indent=2))
    print(out['batch_matches_sorted'],out['steps'],out['cpu_wall_ms_p50_p95_p99'])
