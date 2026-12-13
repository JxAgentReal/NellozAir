import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import json,time,sys,hashlib
from live import ROOT,Frozen,Live,Path,np,short
model=Live()
base=Frozen()
rawroot=Path(sys.argv[1])
docs=[json.loads(f.read_bytes()) for f in sorted(rawroot.glob('*.json'))]
doc=next(d for d in docs if d.get('state')=='confirmed' and len(d['cues'])==13 and d.get('observed_gaps',0)==0)
raw=np.array([json.loads(l)['samples'] for l in (rawroot/doc['stream']).read_bytes().splitlines()],dtype=np.uint16).reshape(-1,8)
features=short(raw[:len(raw)//256*256])[8:]
cost=[];checks=0
for serial in range(0,len(features),3):
    window=raw[serial*256:serial*256+3072]
    assert np.allclose(short(window[-1024:]),features[serial])
    ref=base.step(window,serial/8)
    start=time.perf_counter()
    res=model.step(serial//3,serial/8,window)
    cost.append((time.perf_counter()-start)*1000)
    assert (ref or '-')==res[0] and np.allclose(model.base.raw,base.raw)
    assert all(0<=a<=1 for a in res[3:])
    checks+=1
out=dict(source=doc['stream'],checked=checks,model_computation_ms=dict(zip(['p50','p95','p99','max'],np.percentile(cost,[50,95,99,100]))),short_sha256=hashlib.sha256((ROOT/'short.joblib').read_bytes()).hexdigest())
print(out)
(ROOT/'runtime.json').write_text(json.dumps(out,indent=2))
