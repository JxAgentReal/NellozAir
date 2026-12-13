import json,joblib,numpy as np,hashlib
from pathlib import Path
from train import features,names
report=json.loads(Path('metrics.json').read_text())['test']
streams=np.load('test.npz')
events=json.loads(Path('test-events.json').read_text())
manifest={d['file'][:-5]:d for d in json.loads(Path('manifest.json').read_text())}
rows=[]
for k,name in enumerate(names[:13]):
    det=[]
    for rnd,key,t,pred,score,j in events:
        if pred!=name:continue
        X=streams[key]
        i=np.flatnonzero(X[:,0]==t)[0]
        assert abs(X[i,3+k]-score)<1e-8
        det.append((score,j is not None and manifest[key]['events'][j][1]==k))
    flags=np.array([v for s,v in sorted(det,reverse=True)])
    tp=int(sum(flags));fp=len(flags)-tp
    assert tp==report['stream_cm'][k][k]
    ap=sum((np.cumsum(flags)/np.arange(1,len(flags)+1))*flags)/4
    rows.append(dict(name=name,TP=tp,FP=fp,FN=4-tp,F1=2*tp/(4+len(flags)),AP_at_fixed_gate=float(ap)))
    print(name,tp,fp,round(ap,3))
assert sum(r['FP'] for r in rows)==report['FP']
result=dict(per_class=rows,post_gate_event_mAP=np.mean([r['AP_at_fixed_gate'] for r in rows]),gate=report['threshold'],sha256={})
print(result['post_gate_event_mAP'])
doc=json.loads((__import__('train').root/next(iter(manifest.values()))['file']).read_text())
with (__import__('train').root/doc['stream']).open() as f:
    x=np.vstack([json.loads(next(f))['samples'] for _ in range(192)])
for file in ['personal-20.joblib','benchmark.joblib']:
    models,gate,order=joblib.load(file)
    assert order==names and gate==report['threshold']
    for model in models:
        p=model.predict_proba(features(x))
        assert p.shape==(1,14) and np.isclose(p.sum(),1)
    result['sha256'][file]=hashlib.sha256(Path(file).read_bytes()).hexdigest()
Path('verified.json').write_text(json.dumps(result,indent=2))
print('checkpoints verified')
