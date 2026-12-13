from focus import *
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=1)
s=Focus()
dest=out
db=joblib.load(here/'cache.joblib')
keys=json.load(open(dest/'splits.json'))['current']['test']
expected=json.load(open(dest/'current.json'))['refit']
ev=[(a['run'],a['seconds'],s.det.p['classes'][a['predicted']]) for a in expected['events'] if a['predicted'] is not None]
seen=[];times=[]
for k in keys:
    s.reset()
    a,b=k.rsplit('-',1)
    data=(Path(__file__).resolve().parents[2]/'local/training/gestures13/train').parent/'check'
    d=json.load(open(data/(a+'.json')))
    rows=list(map(json.loads,(data/d['stream']).open('rb')))
    seq=np.array([v['sequence'] for v in rows]);clock=np.array([v['band_timestamp_us'] for v in rows])
    ix=[0]+(np.flatnonzero((np.diff(seq)!=1)|(abs(np.diff(clock)-7812.5)>2500))+1).tolist()+[len(rows)]
    n=0
    for row in rows[ix[int(b)]:ix[int(b)+1]]:
        z=s.feed(row)
        if z:
            times.append(z['compute_ms'])
            assert abs(z['t']-db[k][3][n])<1e-5
            if z['gesture'] and db[k][5][n]:seen.append((k,z['t'],z['gesture']))
            n+=1
    assert n==len(db[k][3])
assert seen==ev,(len(seen),len(ev),list(set(ev)^set(seen))[:4])
print(len(times),len(seen),np.percentile(times,[50,95,99]))
(dest/'verified.json').write_text(json.dumps(dict(windows=len(times),events=seen,parity=True,compute_ms_p50_p95_p99=np.percentile(times,[50,95,99]).tolist(),hashes={v.name:sha(v) for v in [*dest.glob('head*.npz'),dest/'lock.json',dest/'splits.json',dest/'manifest.json',here/'mined.joblib',here/'context.joblib',root/'round100/full100.joblib']}),indent=2))
