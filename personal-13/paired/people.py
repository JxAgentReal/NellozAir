"""Cross-hardware exploratory zero-personal-calibration experiment. Keep official test people out of pose training."""
from pathlib import Path
src=Path(__file__).with_name('band_public.py').read_text()
exec(src.split('s=json.load(open(out.parent')[0])
from emg2pose_data import read_bdf,targets
from train_hand_pose import pose_labels
users=json.load(open(pub/'dedup.json'))['evaluation_rosters']['test']
held=torch.load(pub/'pose158.pt',weights_only=True)
assert len(users)==19 and set(held['users']).isdisjoint(users)
head.load_state_dict(held['state'])
folder=out/'people';folder.mkdir(exist_ok=True)
manifest=[]
for u in users:
    for f in sorted((cache/'emg2pose-bdf').glob('*--'+u+'.bdf')):
        path=folder/(f.stem+'.npz')
        manifest.append(dict(id=u,file=f.name,sha=hashlib.sha256(f.read_bytes()).hexdigest()))
        if path.exists():continue
        emg,joints=read_bdf(f)
        # 8 even electrodes at 2kHz, same fixed signal for both systems.
        # Convert research microvolts to hypothetical band units, NOT a calibrated sensor transform.
        steps=np.arange(len(emg)*2048//2000)*2000//2048
        raw=emg[steps,::2].astype('f')/scale
        stamp,q=infer(raw)
        ends=np.floor(stamp*2048).astype(int)
        x=np.vstack([external(np.stack([raw[j-1024:j] for j in sub])) for sub in np.array_split(ends,1+len(ends)//256)])
        n=len(raw)//256
        # Shared comparison clock: latest completed 64 ms estimate as of each 125 ms decision.
        t=np.arange(12,n+1)/8
        idx=np.searchsorted(stamp,t,'right')-1
        bins=np.floor(stamp*2000+.5).astype(int)
        z=np.lib.stride_tricks.sliding_window_view(joints,128,axis=0)[bins-128]
        bad=(np.max(np.abs(z),axis=1)<2e-5)|~np.isfinite(z).all(axis=1)
        valid=np.convolve((bad.mean(1)<=.03).astype(int),np.ones(7),'full')[:len(z)]==7
        truth=pose_labels(targets(np.median(np.nan_to_num(z),axis=2)),f.stem.split('--')[0])
        ok=(idx>=0)&valid[idx]
        assert np.isfinite(raw).all()
        np.savez(path,raw=raw[:n*256],t=t,valid=ok,y=truth[idx],q=q[idx],env=x[idx])
    print(u,len(manifest),flush=True)
(out/'people_files.json').write_text(json.dumps(manifest,indent=2))
