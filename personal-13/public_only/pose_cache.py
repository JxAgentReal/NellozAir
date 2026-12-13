"""Only public emg2pose data. One source per subject. Retain all repetitions with positive proxies."""
from pathlib import Path
import numpy as np, json, hashlib, csv, collections, time
here=Path(__file__).resolve().parent
cache=here.parents[1]/'NellozAir-FastPath/.fastpath'
main=cache/'emg2pose-full'
bdf=cache/'emg2pose-teacher/causal-windows-95370f617756'
files=sorted((main/'teacher-windows').glob('*.npz'))
ids={p.stem.split('--')[1] for p in files}
files+=[p for p in sorted(bdf.glob('*.npz')) if p.stem.split('--')[1] not in ids]
names={row['original_user']:row['participant_id'] for row in csv.DictReader(open(main/'participants.tsv'),delimiter='\t')}
split={}
for r in csv.DictReader(open(main/'metadata.csv',encoding='utf-8-sig')):
    k=names[r['user']]
    kind=r['split'] if r['held_out_user']=='True' else 'train'
    assert split.setdefault(k,kind)==kind
print(len(files),len(ids),collections.Counter(split.values()))
manifest=[];folder=here/'pose'
folder.mkdir(exist_ok=True)
people=collections.defaultdict(list)
for f in files:people[f.stem.split('--')[1]].append(f)
for ix,(person,paths) in enumerate(sorted(people.items())):
    group=[];rng=np.random.default_rng(873+int(person[4:]))
    for p in paths:
        raw=p.read_bytes()
        with np.load(p,allow_pickle=False) as pack:
            truth=pack['truth'];angles=pack['angles'];frame=pack['frame']
        valid=np.isfinite(angles).all(axis=(1,2))
        end=np.r_[True,np.diff(frame)!=128] if len(frame) else np.array([],bool)
        # One summary per short stride within a positive run; include all run starts.
        pos=truth.any(1)&valid
        start=np.r_[True,(truth[1:]!=truth[:-1]).any(1)]|np.r_[True,end[1:]] if len(pos) else pos
        hit=np.flatnonzero(pos&(start|(np.arange(len(pos))%4==0)))
        bg=np.flatnonzero(valid&~pos)
        neg=np.sort(rng.choice(bg,size=min(len(bg),max(10,len(hit)//2)),replace=False))
        keep=np.sort(np.r_[hit,neg])
        manifest.append(dict(path=str(p.relative_to(cache)),sha=hashlib.sha256(raw).hexdigest(),user=person,split=split[person],n=len(frame),n_valid=int(valid.sum()),positive=int(pos.sum()),kept=len(keep)))
        if len(keep):
            group.append((angles[keep],truth[keep],frame[keep],np.full(len(keep),len(manifest)-1,'i4')))
    if group:
        a,y,t,i=map(np.concatenate,zip(*group))
        np.savez(folder/(person+'.npz'),angles=a,y=y,t=t,record=i)
    if ix%20==0:print(ix,person,len(manifest),sum(r['kept'] for r in manifest),flush=True)
(here/'pose_manifest.json').write_text(json.dumps(manifest))
(here/'people.json').write_text(json.dumps(split,indent=2))
print('done',len(people),len(manifest),sum(x['kept'] for x in manifest))
