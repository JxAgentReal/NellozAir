"""Frozen confirmed attempts on the new focus schedule."""
from pathlib import Path
import sys,os,hashlib,collections,json,joblib
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
out=Path(__file__).resolve().parent
sys.path[:0]=[str(out.parent/k) for k in ('focus220','command230','adapt240')]
sys.path.insert(0,str(out.parent/'rest250'))
from worker250 import Live250
from stream import spatial,features,pattern,joblib,np,softmax,json,both,short
from rest import features as rest_inputs,fast_predict
sys.path.insert(0,str(out.parent/"command230"))
from compare import classes,frame,candidate,evaluate,metrics
from filter250 import apply
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=1)
src=(Path(__file__).resolve().parents[2]/'local/training/gestures13/custom')
docs=sorted([d for f in src.glob('*.json') if len(f.stem)==32 and (d:=json.load(open(f))).get('label_source')!='studio_everyday_block' and d['capture_session']=='nelloz-capture-EXAMPLE-31cb' and d['state']=='confirmed'],key=lambda d:d['started_ms'])
manifest=json.load(open(out.parent/"rest250/focus-all-audit.json"))
docs=docs[:20]
assert [f["run"] for f in docs]==[v["run"] for v in manifest]
ds=[];audit=[];last=json.load(open(out.parent/'rest250/audit.json'))['segments'][-1]['end']
for d in docs:
    raw=(src/d['stream']).read_bytes()
    rows=[r for r in map(json.loads,raw.splitlines()) if r['sequence']>last]
    if not d['cues'][0]['confirmed']:
        assert d['round_number']==43
        d['cues']=d['cues'][1:]
        rows=[r for r in rows if r['sequence']>=d['cues'][0]['timing']['first_sequence']]
    assert all(c['confirmed'] for c in d['cues'])
    assert np.all(np.diff([r['sequence'] for r in rows])==1)
    last=rows[-1]['sequence']
    rows=rows[:len(rows)//16*16]
    t=np.array([(r['band_timestamp_us']+7812.5)/1e6 for r in rows[191::16]])
    ev=[(c['timing']['first_sample_band_us']/1e6+.8,list(classes).index(c['id'])) for c in d['cues']]
    y=np.full(len(t),13)
    for s,c in ev:
        y[(t>=s)&(t<=s+2.35)]=-1
        pos=(t>=s+.68)&(t<s+1.81)
        assert pos.sum()>=7
        y[pos]=c
    x=np.array([r['samples'] for r in rows],dtype='u2').reshape(-1,8)
    l=both(x)[:,248:];u=short(x)[8:]
    assert len(t)==len(l)==len(u)
    ds.append((d['round_number'],d['run'],l,t,ev,np.ones(len(t),bool),np.zeros(len(t),bool),None,u,y))
    audit.append(dict(run=d['run'],sha256=hashlib.sha256(raw).hexdigest(),events=ev))
(out/'focus-all-audit.json').write_text(json.dumps(audit,indent=2))
reader=Live250()
net=reader.model
m=net.model
code=(out.parent/'adapt240/baseline.py').read_text()
exec(code[code.index('specialist='):code.index('split=json')])
sets=[pack(d) for d in ds]

assert json.loads(json.dumps(audit))==manifest
old=out.parent/'adapt240'
rest=out.parent/'rest250'
days=joblib.load(rest/'daily.joblib')
packs=joblib.load(rest/'daily-240.joblib')
for k in ['first0','second0','holdout0']:
    ds.append(days[k]);sets.append(packs[k])
sp=json.load(open(old/'splits.json'))['full']
prior=joblib.load(old/'baseline.joblib')
other=joblib.load(out.parent/'three_stage/cache.joblib')
for k in sp['test']:
    ds.append(other[k]);sets.append(prior[k])
parts=['train']*10+['dev']*3+['test']*7+['negative','negative','daily']+['control']*len(sp['test'])
assert len(parts)==len(ds)==len(sets)
def col(i):return np.concatenate([r[i] for r in ds])
indices={p:[d[1] for d,tag in zip(ds,parts) if tag==p] for p in set(parts)}
assert not set(indices['control']).intersection(sp['train'])
(out/'splits.json').write_text(json.dumps(indices,indent=2))
for name in indices:print(name,sum(len(r[4]) for r,t in zip(ds,parts) if t==name))
np.savez(out/'extra.npz',ids=[r[1] for r in ds],lens=[len(x[3]) for x in ds],long=col(2).astype('f'),short=col(8).astype('f'),y=col(9),valid=col(5),day=col(6),parts=parts)
joblib.dump(([(r[0],r[1],None,*r[3:7]) for r in ds],sets),out/'streams.joblib')
