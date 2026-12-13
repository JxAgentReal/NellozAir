from calibrated_stream import *
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=1)
s=CalibratedFocus()
dest=out
db=joblib.load(here/'cache.joblib')
keys=json.load(open(dest/'splits.json'))['current']['test']
expected=json.load(open(motion_dir/'current-final.json'))
qfile=np.load(motion_dir/'current-calibrated.npz')
probs=qfile['calibrated'];errors=[]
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
            if s.posterior is None: q=s.likelihood(np.stack(s.x),np.stack(s.u))[0]
            else: q=s.posterior
            assert np.argmax(q)==np.argmax(probs[len(times)-1])
            errors.append(float(np.max(abs(q-probs[len(times)-1]))))
            if z['gesture'] and db[k][5][n]:seen.append((k,z['t'],z['gesture']))
            n+=1
    assert n==len(db[k][3])
assert seen==ev,(len(seen),len(ev),list(set(ev)^set(seen))[:4])
print('max error',max(errors),flush=True)
assert max(errors)<2e-6
print(len(times),len(seen),np.percentile(times,[50,95,99]))
(motion_dir/'verified-final.json').write_text(json.dumps(dict(max_probability_error=max(errors),all_argmax_equal=True,windows=len(times),events=seen,parity=True,compute_ms_p50_p95_p99=np.percentile(times,[50,95,99]).tolist(),hashes={v.name:sha(v) for v in [*dest.glob('head*.npz'),motion_dir/'policy.json',motion_dir/'accept.json',motion_dir/'calibration.json',dest/'calibration.py',dest/'calibrated_stream.py',motion_dir/'current-head.npz',dest/'ppl/policy.json',dest/'motion_stream.py',dest/'motion_features.py',dest/'splits.json',dest/'manifest.json',here/'mined.joblib',here/'context.joblib',root/'round100/full100.joblib']}),indent=2))
