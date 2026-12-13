import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import joblib,json,sys,hashlib
from short import short,np
from collections import defaultdict
root=Path(sys.argv[1]).resolve()
p=Path(__file__).resolve().parent
os.chdir(p)
sys.path.insert(0,'../frozen67')
from detector import both
old=joblib.load('../refine/data.joblib')[0]
new=joblib.load('../round60/gestures.joblib')+joblib.load('../round60/daily.joblib')
mf=json.load(open('../round60/manifest.json'))
legacy={Path(m['file']).stem:m for m in json.load(open('../refine/manifest.json'))}
latest={Path(m['file']).stem:m for m in mf['files']}
gaps=dict(mf['breaks'])
daily=defaultdict(list)
for m in latest.values():
    if m['type']=='studio_everyday_block':daily[m['session']].append(m)
def read(folder,m):
    file=root/folder/m['file']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==m['sha256']
    stream=file.parent/json.loads(file.read_bytes())['stream']
    with stream.open('rb') as f:return [json.loads(l) for l in f]
out={};splits=defaultdict(set)
from scipy.signal import sosfilt
fp=(p.parents[1]/'NellozAir-FastPath').resolve()
sys.path.insert(0,str(fp))
from nelloz.fist_transfer import TransferProfile,FILTERS
profile=TransferProfile(fp/'.fastpath/faust-und-oeffnen.npz')
special={}
for n,(r,k,x,t,events,ok,rest) in enumerate(old+new):
    if k in legacy:
        m=legacy[k]
        rows=read('train' if m['round']<=20 else 'check',m)
        part='old'
    else:
        stem,i=k.rsplit('-',1)
        if stem in daily:
            rs={}
            for m in daily[stem]:
                for a in read('continuation',m):rs[a['sequence']]=a
            rows=[rs[j] for j in sorted(rs)]
        else:
            m=latest[stem]
            rows=read('continuation',m)
        bounds=[0]+gaps.get(stem,[])+[len(rows)]
        rows=rows[bounds[int(i)]:bounds[int(i)+1]]
        part='A' if r<=55 else 'B'
    splits[part].add(m['session'])
    raw=np.array([a['samples'] for a in rows[:len(rows)//16*16]],dtype=np.uint16).reshape(-1,8)
    f=short(raw)[8:]
    assert len(f)==len(x),(k,len(f),len(x))
    assert np.allclose(both(raw[:3072])[:,248:],x[0],atol=1e-4),(k,x[0,:3])
    out[k]=f
    if part!='old':
        z=raw.astype('f')
        z-=z[0].copy()
        powers=[]
        for filt in FILTERS:
            sig=sosfilt(filt,z,axis=0)
            power=(sig[:len(sig)//131*131].reshape(-1,131,8)**2).mean(1)
            powers.append(.5*np.log10(np.maximum(1e-20,power)))
        features=np.clip(np.stack(powers,axis=1)-profile.reference,-1.5,2.8)
        special[k]=[(int(np.ceil((i+1)*131/16)),profile.classify(features[i-4:i+1])) for i in range(4,len(features))]
    if n%15==0:print(n,k,flush=True)
assert sum(map(len,splits.values()))==len(set.union(*splits.values()))
extra=[]
for file in sorted((root.parent/'fist').glob('*.json')):
    for a in json.loads(file.read_bytes()).get('trials',[]):
        if len(a['samples'])==1024:
            extra.append((file.stem,{'open':3,'rest':13,'fist':2}[a['label']],short(a['samples'])[0]))
joblib.dump(special,'transfer.joblib')
joblib.dump((out,extra),'features.joblib')
Path('split.json').write_text(json.dumps({k:sorted(v) for k,v in splits.items()},indent=2))
print('done',len(out),len(extra))
