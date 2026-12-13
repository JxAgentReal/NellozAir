"""Frozen confirmed attempts on the new focus schedule."""
from pathlib import Path
import sys,os,hashlib,collections,json,joblib
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
out=Path(__file__).resolve().parent
sys.path[:0]=[str(out.parent/k) for k in ('focus220','command230','adapt240')]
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
assert 6<=len(docs)<=30
ds=[];audit=[];last=json.load(open(out/'audit.json'))['segments'][-1]['end']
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
a={k:np.concatenate([z[k] for z in sets]) for k in sets[0]}
activity=np.array([fast_predict(reader.newmodel,r) for d in ds for r in rest_inputs(d[2].astype('f'),d[8].astype('f'))])
for tag in ('240','250'):
    cfg=reader.policy
    p,l=frame(a['q'],a['trig'],a['g'],a['ctx'],activity if tag=='250' else a['rest'],cfg)
    k,v,s=candidate(p,a['trig'],l,cfg,a['ctx'])
    if tag=='250':
        p,s=apply(p,s,activity,reader.rule)
        k,v,s2=candidate(p,a['trig'],l,cfg,a['ctx'])
        s=np.where(s<0,-abs(s2),s2)
    res=evaluate([d[:7] for d in ds],k,v,s,cfg,True)
    res.update(metrics(p,a))
    (out/f'focus-all-{tag}.json').write_text(json.dumps(res,indent=2))
    np.savez_compressed(out/f'focus-all-{tag}.npz',p=p,y=a['y'],activity=activity,score=s,t=np.concatenate([d[3] for d in ds]))
    print(tag,res['TP'],res['FP'],res['FN'],res['gesture_F1'],res['per_class'])
