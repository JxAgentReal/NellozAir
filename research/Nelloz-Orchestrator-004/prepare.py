"""Build causal, isolated research features. Run from any working directory."""
from pathlib import Path
import sys, time, hashlib, json, os
os.environ['OPENBLAS_NUM_THREADS']='1'
OUT=Path(__file__).resolve().parent
PROJECT=OUT.parents[1]/'work'/'NellozAir-FastPath'
ARCH=PROJECT/'.fastpath'/'emg2pose-full'
TEACHER=ARCH.parent/'emg2pose-teacher'
sys.dont_write_bytecode=True
sys.path[:0]=[str(p) for p in (PROJECT/'training',PROJECT,TEACHER/'reference',TEACHER/'deps',ARCH.parent/'emg-train-deps',ARCH.parent/'emg-torch')]
import numpy as np
from emg2pose_data import CURL
from nelloz.hand_pose import POSES
SEED=413207
DT=np.dtype([('x','<f2',(258,)),('y','?',(13,)),('sample','<i4'),('rec','<i4')])
def write(name,obj):
    tmp=OUT/(name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(OUT/name)
def read(name):return json.loads((OUT/name).read_text(encoding='utf8'))
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def angles_to_hand(x):
    curl=(np.abs(x[...,CURL]) @ np.array([.20,.58,.22],np.float32))/1.22
    thumb=(np.abs(x[...,2:3])*.55+np.abs(x[...,3:4])*.45)/.95
    spread=np.abs(x[...,4:5]-x[...,8:9])/.50
    return np.concatenate([curl,thumb,spread],-1).clip(0,1)
def features(a,at,emg):
    # All times in samples. at[i] is the first sample in the newest complete 128-sample bin.
    ix=at//128
    assert ix.min()>=15 and ix.max()<len(emg) and (np.diff(at)>0).all()
    assert np.all((ix+1)*128<=at+128)
    env=emg[:,1:5,::2].astype('f').mean(1)
    env=np.nan_to_num(env,nan=0.,posinf=4.,neginf=-5.).clip(-5.,4.)
    env=env-env[:15].mean(0)
    burst=np.concatenate([env[ix-i] for i in [0,1,2,4]],1)
    now=angles_to_hand(a[:,[ -1,-2,-3,-5]].astype('f'))
    q=now[:,0]
    dq=q-now[:,2]
    base=np.concatenate([q,q*q,np.abs(dq),env[ix],env[ix]**2],1)
    sums=np.vstack((np.zeros((1,base.shape[1])),np.cumsum(base,axis=0,dtype=np.float64)))
    blocks=[a.reshape(len(a),140),q,dq,q-now[:,3],burst]
    for width in [32,192]:
        start=np.searchsorted(at,at-width*128,side='right')
        stats=((sums[1:]-sums[start])/(np.arange(1,len(a)+1)-start)[:,None]).astype('f')
        for s,w in [(0,6),(18,8)]:
            v=stats[:,s+w:s+w*2]
            v[:]=np.sqrt(np.maximum(0,v-stats[:,s:s+w]**2))
        blocks.append(stats)
    return np.concatenate(blocks,1).astype('e')
def data(fold):return np.memmap(OUT/(fold+'.bin'),dtype=DT,mode='r')
def main():
    from train_meta_gesture_head import validation_roster,roster
    val,test=validation_roster(ARCH),roster(ARCH)
    assert not val & test
    files=sorted((ARCH/'teacher-windows').glob('*.npz'),key=lambda f:hashlib.sha256((str(SEED)+f.name).encode()).digest())
    if (OUT/'source_manifest.json').exists():
        files=[ARCH/'teacher-windows'/fn for fn in read('source_manifest.json')]
    else:write('source_manifest.json',[f.name for f in files])
    groups={k:[] for k in ('validation','train','test')}
    for f in files:
        p=f.stem.split('--')[1]
        groups['test' if p in test else 'validation' if p in val else 'train'].append(f)
    print('snapshot',len(files),{k:len(v) for k,v in groups.items()},flush=True)
    t0=time.monotonic()
    for k,paths in groups.items():
        if (OUT/(k+'.json')).exists() and (OUT/(k+'.bin')).exists():continue
        manifest=[]; excluded=[]; counts=np.zeros(13,'i8'); used=counts.copy()
        subjects=set(); n=m=0
        rng=np.random.default_rng(SEED)
        with open(OUT/(k+'.partial'),'wb') as out:
            for i,f in enumerate(paths):
                who=f.stem.split('--')[1]
                with np.load(f) as obj:
                    at=obj['frame']; y=obj['truth']; angles=obj['angles']
                if not len(at) or not (ARCH/'features'/f.name).exists():
                    excluded.append([f.name,'empty' if not len(at) else 'missing_spectra'])
                    continue
                with np.load(ARCH/'features'/f.name) as s: emg=s['emg']
                if not np.isfinite(angles).all():raise ValueError(f.name)
                x=features(angles,at,emg)
                # Training-only sampling; all held-out positive and negative frames stay in time order.
                if k=='train':
                    prob=np.where(y[:,7:11].any(1),1.,np.where(y.any(1),.35,.105))
                    take=np.flatnonzero(rng.random(len(y))<prob)
                else: take=slice(None)
                rows=np.empty(len(y[take]),dtype=DT)
                rows['x']=x[take];rows['y']=y[take];rows['sample']=at[take];rows['rec']=len(manifest)
                out.write(rows.tobytes())
                manifest.append([f.name,who,m,len(rows),len(y)])
                n+=len(y); m+=len(rows);counts+=y.sum(0);used+=rows['y'].sum(0);subjects.add(who)
                if i%1500==1499:print(k,i+1,n,m,round(time.monotonic()-t0,1),flush=True)
        (OUT/(k+'.partial')).replace(OUT/(k+'.bin'))
        print(k,'complete',len(subjects),n,m,round(time.monotonic()-t0,1),flush=True)
        write(k+'.json',dict(subjects=sorted(subjects),records=manifest,excluded=excluded,frames=n,
              kept=m,counts=counts.tolist(),kept_counts=used.tolist(),columns=['file','person','offset','kept','total']))
if __name__=='__main__':main()
