import os,sys,hashlib,collections,json
from pathlib import Path
out=Path(__file__).resolve().parent
os.environ['OPENBLAS_NUM_THREADS']='1'
from envelope import personal,np
import joblib
root=(Path(__file__).resolve().parents[2]/'local/training/gestures13/train').parent
legacy={Path(m['file']).stem:m for m in json.load(open(out.parent/'refine/manifest.json'))}
mf=json.load(open(out.parent/'round60/manifest.json'))
latest={Path(m['file']).stem:m for m in mf['files']}
n80=json.load(open(out/'manifest.json'))
new={Path(m['name']).stem:m for m in n80['documents']}
gaps=dict(mf['breaks'])
daily=collections.defaultdict(list)
for m in latest.values():
    if m['type']=='studio_everyday_block':daily[m['session']].append((root/'continuation'/m['file']))
for m in new.values():
    if m.get('daily'):daily[m['session']].append(root/'continuation'/m['name'])
def read(path):
    doc=json.loads(path.read_bytes())
    return [json.loads(l) for l in (path.parent/doc['stream']).open('rb')]
ds=joblib.load(out.parent/'refine/data.joblib')[0]+joblib.load(out.parent/'round60/gestures.joblib')+joblib.load(out.parent/'round60/daily.joblib')
groups,_=joblib.load(out/'features.joblib')
ds+=sum(groups.values(),[])
features={};cached={}
for n,(r,k,x,t,e,v,d) in enumerate(ds):
    if k in legacy:
        m=legacy[k]
        rows=read(root/('train' if m['round']<=20 else 'check')/m['file'])
    else:
        stem,i=k.rsplit('-',1)
        if stem in daily:
            if stem not in cached:
                rs={a['sequence']:a for f in daily[stem] for a in read(f)}
                cached[stem]=[rs[j] for j in sorted(rs)]
            rows=cached[stem]
        elif stem in new:
            m=new[stem];rows=read(root/('check' if m['group']=='check' else 'continuation')/m['name'])
        else:rows=read(root/'continuation'/latest[stem]['file'])
        seq=np.array([v['sequence'] for v in rows]);clock=np.array([v['band_timestamp_us'] for v in rows])
        bounds=[0]+(np.flatnonzero((np.diff(seq)!=1)|(abs(np.diff(clock)-7812.5)>2500))+1).tolist()+[len(rows)]
        rows=rows[bounds[int(i)]:bounds[int(i)+1]]
        assert abs((rows[191]['band_timestamp_us']+7812.5)/1e6-t[0])<.00001
    raw=np.array([a['samples'] for a in rows[:len(rows)//16*16]],dtype=np.uint16).reshape(-1,8)
    features[k]=personal(raw)[8:]
    assert len(features[k])==len(t),(k,len(features[k]),len(t))
    if n%40==0:print(n,len(ds),flush=True)
joblib.dump(features,out/'envelopes.joblib')
print('OK',sum(len(a) for a in features.values()))
