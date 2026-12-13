"""Evaluate the frozen public 13-label estimator on the same recorded inputs as the personal replays."""
import sys,json,time,hashlib
from pathlib import Path
out=Path(__file__).resolve().parent
pub=out.parent/'public_only'
sys.path.insert(0,str(pub))
# Reuse exact locked inference, keep historical evaluation artifacts read-only.
src=(pub/'band_eval.py').read_text()
exec(src.split('streams=[];preds=[]')[0])
exec('@torch.no_grad()'+src.split('@torch.no_grad()')[1].split('for name,rows,truth,daily in streams:')[0])
sys.path.insert(0,str(out.parent/'round80'))
from envelope import external
s=json.load(open(out.parent/'three_stage/splits.json'))
docs={d['name'][:-5]:d for d in doc80+doc100}
def read(d):
    r=data/('custom' if d['group']=='custom' else 'check' if d['group']=='check' else 'continuation')/d['stream']
    blob=r.read_bytes()
    assert hashlib.sha256(blob).hexdigest()==d['raw_sha256']
    return [json.loads(l) for l in blob.splitlines()]
def segment(key):
    stem,index=key.rsplit('-',1)
    if stem in docs:r=read(docs[stem])
    else:
        z={v['sequence']:v for d in docs.values() if d['session']==stem and d.get('daily') for v in read(d)}
        r=[z[j] for j in sorted(z)]
    seq=np.array([v['sequence'] for v in r]);clock=np.array([v['band_timestamp_us'] for v in r])
    bounds=[0]+(np.flatnonzero((np.diff(seq)!=1)|(abs(np.diff(clock)-7812.5)>2500))+1).tolist()+[len(r)]
    a=r[bounds[int(index)]:bounds[int(index)+1]]
    return np.array([v['samples'] for v in a],dtype='f').reshape(-1,8),a[0]['band_timestamp_us']/1e6
pred=out/'public'
pred.mkdir(exist_ok=True)
for tag in ['current','transfer','dev']:
    for i,k in enumerate(s[tag]['test']):
        target=pred/(k+'.npz')
        if target.exists():continue
        raw,start=segment(k)
        t0=time.perf_counter()
        stamp,q=infer(raw)
        ends=np.floor(stamp*2048).astype(int)
        assert ends.min()>=1024 and ends.max()<=len(raw)
        x=np.vstack([external(np.stack([raw[j-1024:j] for j in sub])) for sub in np.array_split(ends,1+len(ends)//256)])
        np.savez(target,t=stamp+start,q=q,x=x,cost=time.perf_counter()-t0)
        if i%20==0:print(tag,i,len(stamp),flush=True)
