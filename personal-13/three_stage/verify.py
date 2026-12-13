from stream import *
s=Stream('rapid')
db=joblib.load(here/'cache.joblib')
keys=json.load(open(here/'splits.json'))['current']['test']
expected=json.load(open(here/'variants_results.json'))['current']['rapid']
events=[(v['run'],v['seconds'],s.det.p['classes'][v['predicted']]) for v in expected['events'] if v['predicted'] is not None]
data=(Path(__file__).resolve().parents[2]/'local/training/gestures13/train').parent/'check'
seen=[];results=[];times=[]
for k in keys:
    s.reset()
    stem,j=k.rsplit('-',1)
    doc=json.load(open(data/(stem+'.json')))
    rows=[json.loads(line) for line in (data/doc['stream']).open('rb')]
    seq=np.array([r['sequence'] for r in rows]);clock=np.array([r['band_timestamp_us'] for r in rows])
    bounds=[0]+(np.flatnonzero((np.diff(seq)!=1)|(abs(np.diff(clock)-7812.5)>2500))+1).tolist()+[len(rows)]
    start=len(results)
    for r in rows[bounds[int(j)]:bounds[int(j)+1]]:
        a=s.feed(r)
        if a:
            i=len(results)-start
            assert abs(a['t']-db[k][3][i])<.00001
            if a['gesture'] and db[k][5][i]:seen.append((k,a['t'],a['gesture']))
            results.append(a)
            times.append(a['compute_ms'])
    assert len(results)-start==len(db[k][3])
    bad=dict(r,sequence=r['sequence']+2)
    assert s.feed(bad) is None and not s.x and s.det.t is None
print('hits+false',len(seen),len(events),'ticks',len(times),'latency',np.percentile(times,[50,95,99,100]),flush=True)
print('differences',list(set(seen)^set(events))[:3])
assert seen==events
for label,p in [('intent',np.load(here/'current_intent.npz')['mined']),('context',np.load(here/'current_context.npy'))]:
    diff=np.max(np.abs(np.array([r[label] for r in results])-p))
    print(label,'max diff',diff)
    assert diff<1e-5
(here/'verification.json').write_text(json.dumps(dict(policy=s.policy,replayed_ticks=len(times),events=seen,parity=True,compute_ms=dict(zip(['median','p95','p99','max'],np.percentile(times,[50,95,99,100]))),gap_resets=len(keys)),indent=2))
