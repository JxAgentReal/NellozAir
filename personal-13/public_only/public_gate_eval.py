"""Only band evaluation reads personal data. Frozen gate and head. No trained per-user normalizers."""
from epn import *
import sys,joblib
sys.path.insert(0,str(here.parent/'round80'))
from envelope import external
data=(Path(__file__).resolve().parents[2]/'local/training/gestures13/train').parent
m=joblib.load(here/'background.joblib')
score=json.load(open(here/'band_eval.json'));ticks=np.load(here/'band_eval.npz')
thr=np.array(score['thresholds'])
daily=[d for d in json.load(open(here.parent/'round100/manifest.json'))['documents'] if d.get('daily')]
rates=[(0,2),(.5,2),(.65,3),(.8,4),(.9,5)]
results={str(k):dict(TP=0,FP=0,daily_FP=0,events=[]) for k in rates}
gates=[]
for i,info in enumerate(score['streams']):
    if info['name']=='daily':
        rs={r['sequence']:r for d in daily for r in map(json.loads,(data/'continuation'/d['stream']).open('rb'))}
        rows=[rs[k] for k in sorted(rs)]
    else:
        f=json.load(open(data/'check'/info['name']))
        rows=list(map(json.loads,(data/'check'/f['stream']).open('rb')))
        bad=np.flatnonzero(abs(np.diff([r['band_timestamp_us'] for r in rows])-7812.5)>2500)
        if len(bad):rows=rows[bad[-1]+1:]
    a=np.asarray([r['samples'] for r in rows],dtype='f').reshape(-1,8)
    mask=ticks['stream']==i
    t=ticks['t'][mask];q=ticks['prediction'][mask]
    ends=np.floor((t-rows[0]['band_timestamp_us']/1e6)*2048).astype(int)
    assert ends.min()>=1024 and ends.max()<=len(a)
    x=np.vstack([external(np.stack([a[j-1024:j] for j in sub])) for sub in np.array_split(ends,1+len(ends)//256)])
    gate=m.predict_proba(x)[:,1]
    gates.append(gate)
    for cutoff,votes in rates:
        stats=results[str((cutoff,votes))]
        prev=last=None;block=-1;used=set();count=0
        for s,b,g in zip(t,q,gate):
            k=int(np.argmax(b/thr))
            if b[k]<thr[k] or g<cutoff:k=None
            if k!=last:last=None
            count=count+1 if k==prev else 1;prev=k
            if k is None or k==last or count<votes or s<block:continue
            last=k;block=s+1.7
            j=next((j for j,(at,c) in enumerate(info['truth']) if j not in used and 0<=s-at<=2.125),None)
            if j is not None:used.add(j)
            hit=j is not None and info['truth'][j][1]==k
            stats['TP' if hit else 'FP']+=1
            stats['daily_FP']+=int(info['name']=='daily')
            stats['events'].append(dict(stream=info['name'],label=score['labels'][k],hit=hit,t=s))
for key,r in results.items():
    r['FN']=score['prompts']-r['TP']
    print(key,r['TP'],r['FN'],r['FP'],r['daily_FP'])
assert results[str(rates[0])]['daily_FP']==score['daily_fp']
np.save(here/'band_intent.npy',np.concatenate(gates))
(here/'public_gate_eval.json').write_text(json.dumps(results,indent=2))
