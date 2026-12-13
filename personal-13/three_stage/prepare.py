"""Cache predictions of the unchanged, pre-existing stage 2 model for each historical split."""
from pathlib import Path
import sys,os,hashlib,json,gc
here=Path(__file__).resolve().parent
root=here.parent
sys.path[:0]=[str(root/k) for k in ['next69','round80']]
from evaluate69 import *
from envelope import personal
from collections import defaultdict
data=(Path(__file__).resolve().parents[2]/'local/training/gestures13/train').parent
e=joblib.load(root/'round80/envelopes.joblib')
g,f=joblib.load(root/'round80/features.joblib');feat.update(f)
h,f=joblib.load(root/'round100/features.joblib');feat.update(f)
recent=h['continuation']+h['custom']+h['daily']
db={}
daily=defaultdict(list)
for tag in ['round80','round100']:
 for d in json.load(open(root/tag/'manifest.json'))['documents']:
    key=Path(d['name']).stem
    if d.get('daily'): daily[d['session']].append(d)
    db[key]=d
def rows(d):
    p=data/('custom' if d['group']=='custom' else 'continuation')/d['stream']
    assert sha(p)==d['raw_sha256']
    return [json.loads(x) for x in p.open('rb')]
for _,k,x,t,*_ in recent:
    stem,j=k.rsplit('-',1)
    if stem in daily:
        a={r['sequence']:r for d in daily[stem] for r in rows(d)}
        a=[a[b] for b in sorted(a)]
    else:a=rows(db[stem])
    seq=np.array([r['sequence'] for r in a]);clock=np.array([r['band_timestamp_us'] for r in a])
    bounds=[0]+(np.flatnonzero((np.diff(seq)!=1)|(abs(np.diff(clock)-7812.5)>2500))+1).tolist()+[len(a)]
    a=a[bounds[int(j)]:bounds[int(j)+1]]
    assert np.allclose((np.array([r['band_timestamp_us'] for r in a[191::16]])+7812.5)/1e6,t,rtol=0,atol=.00001)
    e[k]=personal(np.array([r['samples'] for r in a[:len(a)//16*16]],dtype='u2').reshape(-1,8))[8:]
    assert len(e[k])==len(t)
print('envelopes ready')
splits={}
dev=old+A+B+g['first15']
for tag,tr,te,model in [('dev',dev,g['last5'],'round80/plus15'),('transfer',dev+g['last5'],recent,'round80/plus20'),('current',dev+g['last5']+recent,g['check'],'round100/full100')]:
    p=root/(model+'.joblib')
    assert sha(p)==p.with_suffix('.sha256').read_text().strip()
    m=joblib.load(p)
    assert m['training_keys']==[d[1] for d in tr]
    assert not set(m['training_keys']).intersection(d[1] for d in te)
    sessions=lambda ds:{daily[k][0]['session'] if k in daily else db[k]['session'] for d in ds for k in [d[1].rsplit('-',1)[0]] if k in db or k in daily}
    tr_s=sessions(tr)|set(sum(json.load(open(root/'grip68/split.json')).values(),[]))
    te_s=sessions(te)
    assert tr_s.isdisjoint(te_s)
    info=splits[tag]=dict(model=model,sha256=sha(p),train_sessions=sorted(tr_s),test_sessions=sorted(te_s),train=m['training_keys'],test=[d[1] for d in te])
    proba=predictall(m,te)['candidate']
    np.save(here/(tag+'.npy'),proba)
    if tag=='current':
        assert np.allclose(proba,np.load(root/'round100/full100-check.npz')['candidate'])
    print(tag,len(tr),len(te),sum(len(d[4]) for d in te),sum(int(d[6].sum()) for d in te)/8,flush=True)
    del m;gc.collect()
ds=tr+te
assert len(ds)==len(set(d[1] for d in ds))
joblib.dump({k:(r,k,x.astype('f'),t,events,v,b,e[k].astype('f'),feat[k].astype('f'),supervision([d])) for d in ds for r,k,x,t,events,v,b in [d]},here/'cache.joblib')
(here/'splits.json').write_text(json.dumps(splits,indent=2))
