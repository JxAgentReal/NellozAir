from pathlib import Path
import sys,os,hashlib,collections,json,joblib
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
out=Path(__file__).resolve().parent
sys.path[:0]=[str(out.parent/k) for k in ('focus220','command230','adapt240')]
from worker240 import Adapted
from stream import spatial,features,pattern,joblib,np,softmax,json,both,short
from rest import features as rest_inputs
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=1)
src=(Path(__file__).resolve().parents[2]/'local/training/gestures13/custom')
docs=sorted([d for f in src.glob('*.json') if (d:=json.load(open(f))).get('label_source')=='studio_everyday_block' and d['capture_session']=='nelloz-capture-EXAMPLE-31cb' and d['round_number']<=44],key=lambda d:d['started_ms'])
assert len(docs)==44
audit=[];db={};meta=[]
for tag,group in zip(('first','second','holdout'),[docs[:12],docs[12:28],docs[28:]]):
    packets={};shared=0
    for d in group:
        f=src/d['stream'];raw=f.read_bytes();c=d['cues'][0]
        assert c['confirmed'] and c['id']=='everyday' and d['state']=='confirmed' and c['samples']==30720 and len(raw)==d['committed_bytes']
        rows=list(map(json.loads,raw.splitlines()))
        assert d['observed_gaps']==0 and (d['channels'],d['sample_hz'])==(8,2048)
        assert rows[0]['sequence']==c['timing']['first_sequence'] and rows[-1]['sequence']==c['timing']['last_sequence']
        for r in rows:
            i=r['sequence']
            if i in packets:
                assert r==packets[i];shared+=1
            packets[i]=r
        audit.append(dict(run=d['run'],group=tag,sha256=hashlib.sha256(raw).hexdigest(),clipped=max(c['signal_quality']['clipped_fraction_by_channel'])))
    rid=np.array(sorted(packets))
    clock=np.array([packets[i]['band_timestamp_us'] for i in rid])
    split=np.where((np.diff(rid)!=1)|(abs(np.diff(clock)-7812.5)>2500))[0]+1
    print(tag,len(rid),shared,len(split),np.diff(rid).max(),flush=True)
    for n,ids in enumerate(np.split(np.arange(len(rid)),split)):
        if len(ids)<192: continue
        rows=[packets[rid[i]] for i in ids[:len(ids)//16*16]]
        raw=np.array([r['samples'] for r in rows],dtype='<u2').reshape(-1,8)
        l=[];u=[]
        for j in range(0,len(raw)-3071,256*256):
            sample=raw[j:j+256*256+2816]
            l.append(both(sample)[:,248:]);u.append(short(sample)[8:])
        x=np.concatenate(l);s=np.concatenate(u)
        t=np.array([(r['band_timestamp_us']+7812.5)/1e6 for r in rows[191::16]])
        assert len(t)==len(x)==len(s) and np.isfinite(x).all() and np.isfinite(s).all()
        key=tag+str(n)
        db[key]=(n,key,x,t,[],np.ones(len(t),bool),np.ones(len(t),bool),None,s,np.full(len(t),13))
        meta.append(dict(key=key,start=rows[0]['sequence'],end=rows[-1]['sequence'],windows=len(t),seconds=len(t)/8))
assert all(a['end']<b['start'] for a,b in zip(meta,meta[1:]))
(out/'audit.json').write_text(json.dumps(dict(docs=audit,segments=meta),indent=2))
print(meta,flush=True)
joblib.dump(db,out/'daily.joblib')
net=Adapted().model
m=net.model
code=(out.parent/'adapt240/baseline.py').read_text()
exec(code[code.index('specialist='):code.index('split=json')])
joblib.dump({k:pack(d) for k,d in db.items()},out/'daily-240.joblib')
print('ready')
