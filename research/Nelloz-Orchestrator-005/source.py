"""Read the Studio journals offline. No hardware connection and no production writes."""
from pathlib import Path
import os,json,sys,time
HERE=Path(__file__).resolve().parent
OLD=HERE.with_name('Nelloz-Orchestrator-004')
sys.path.insert(0,str(OLD))
sys.dont_write_bytecode=True
from band_replay import legacy,load_reference,TEACHER,extract,band_signal,trace,POSES,tensor,torch,expanded,predict,load,read,sha,np
torch.set_num_threads(3)
ROOT=legacy/'nelloz-training'/'gestures13'
def write(name,obj):
    tmp=HERE/(name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(HERE/name)
def doc(path):return json.loads(Path(path).read_text(encoding='utf8'))
def inventory():
    rows=[];skipped=[]
    for role in ['train','check']:
        for path in sorted((ROOT/role).glob('*.json')):
            m=doc(path)
            if role!='train' or m['state']!='confirmed' or m['round_number']>10:
                skipped.append([path.name,role,m['state'],m['round_number']]);continue
            assert m['role']==role and m['sample_hz']==2048 and m['channels']==8 and m['hand']=='right'
            rows.append((m['started_ms'],path.name))
    return {'ordered_manifests':[k for _,k in sorted(rows)],'outside_snapshot':skipped,'source':str(ROOT),'protocol_sha256':sha(HERE/'protocol.json')}
def more_features(raw,ms):
    # The same past five-band energies used by the Studio research code. Absolute levels
    # preserve channel identity. No calibration computed across query examples.
    e=trace(band_signal(raw),2000)
    t=(np.rint(ms*2).astype(int)//128)-1
    assert t.min()>=15 and t.max()<len(e)
    a=np.clip(e[:,1:5],-4.,5.)
    env=a.mean(1)
    centered=env-env.mean(1,keepdims=True)
    s=np.concatenate([env,centered],1)
    feat=[s[t-i] for i in (0,1,2,4,6,9,13)]
    for width in (3,7,14):
        window=s[t[:,None]-np.arange(width)]
        feat.extend([window.mean(1),window.std(1),window.max(1)])
    feat.extend([a[t].reshape(len(t),-1),a[t[:,None]-np.arange(5)].mean(1).reshape(len(t),-1)])
    assert np.all((t+1)*128<=np.rint(ms*2))
    return np.concatenate(feat,1)
@torch.inference_mode()
def prepare():
    stamp=time.monotonic()
    if not (HERE/'snapshot.json').is_file():write('snapshot.json',inventory())
    snap=doc(HERE/'snapshot.json')
    assert snap['protocol_sha256']==sha(HERE/'protocol.json')
    lock=read('locked.json')
    assert lock['best_new']=='L' and sha(OLD/'L.pt')==lock['hashes']['L']
    assert read('frozen.json')['teacher']==sha(TEACHER/'model.safetensors')
    calib=doc(TEACHER/'meta-real-band.json')
    model=load_reference(TEACHER)
    net,_=load('L')
    counts=np.zeros((10,14),'i4')
    records=[];blocks=[];events=[];ignored=[]
    sessions={};seen=set();total_clips=0
    for rid,name in enumerate(snap['ordered_manifests']):
        path=ROOT/'train'/name
        m=doc(path)
        stream=path.parent/m['stream']
        assert m['state']=='confirmed' and stream.stat().st_size==m['committed_bytes']
        fingerprint=sha(stream)
        assert fingerprint not in seen;seen.add(fingerprint)
        packets=[json.loads(line) for line in stream.open(encoding='utf8')]
        seq=np.array([p['sequence'] for p in packets],dtype='i8')
        us=np.array([p['band_timestamp_us'] for p in packets],dtype='i8')
        assert np.all(np.diff(seq)==1) and np.all(abs(np.diff(us)-7812.5)<2500)
        session=m['capture_session'];round_id=m['round_number']
        if session in sessions:assert us[0]>sessions[session], 'overlapping acquisition times'
        sessions[session]=us[-1]
        raw=np.array([p['samples'] for p in packets],'f')
        assert raw.shape==(len(packets),16,8) and raw.min()>=0 and raw.max()<=65535
        raw=raw.reshape(-1,8)
        f,ms=extract(model,raw,calib['selected_input_scale'],calib['selected_channel_rotation'])
        x=tensor(f)
        p=predict(net,x)
        z=net.layers[:-1](((expanded(x)-net.mean)*net.inv).clamp(-6,6))
        h=torch.cat([z,x[:,158:190]],1).numpy()
        s=more_features(raw,ms)
        tick=ms*2048/1000
        ix=np.minimum((tick/16).astype(int),len(us)-1)
        clock=us[ix]+(tick-ix*16)*1e6/2048
        target=np.zeros((len(f),13),bool)
        valid=np.ones(len(f),bool);bg=np.ones(len(f),bool);neg=np.zeros(len(f),bool)
        group=np.full(len(f),-1,'i4');elapsed=np.full(len(f),np.nan)
        for c in m['cues']:
            if not c['confirmed']:
                # Mask rejected prompts, including transitions, and never count them as background.
                wall=(np.array([p['host_received_unix_ms'] for p in packets])[ix])
                valid[(wall>=c['start_ms']-150)&(wall<=c['end_ms']+250)]=False
                ignored.append(dict(record=rid,id=c['id'],reason=c.get('invalid','not confirmed')))
                continue
            t=c['timing']
            assert seq[0]<=t['first_sequence']<=t['last_sequence']<=seq[-1]
            assert c['signal_quality']['packet_continuity']=='checked'
            assert c['samples']==(c['end_ms']-c['start_ms'])*2048//1000
            origin=t['first_sample_band_us']+(c['cue_ms']-c['start_ms'])*1000
            delta=(clock-origin)/1000.
            if c['id']=='everyday':
                assert c['samples']==30720
                neg|=(delta>=0)&(delta<15000);counts[round_id-1,-1]+=1;continue
            j=POSES.index(c['id']);counts[round_id-1,j]+=1
            hold=(delta>=0)&(delta<1800);core=(delta>=250)&(delta<1100)
            assert core.sum()>=12 and valid[core].all()
            target[core,j]=True
            bg[hold]=False;group[hold]=len(events);elapsed[hold]=delta[hold]
            events.append(dict(id=len(events),round=round_id,record=rid,gesture=c['id'],column=j,cue_ms=c['cue_ms'],
                               cue_band_us=origin,manual=c.get('manual'),core_frames=int(core.sum())))
        blocks.append(dict(h=h,s=s,p=p,y=target,valid=valid,bg=bg,neg=neg,group=group,elapsed=elapsed,clock=clock,
                           rec=np.full(len(f),rid),fold=np.full(len(f),round_id)))
        records.append(dict(record=rid,session=session,round=round_id,manifest=name,manifest_sha256=sha(path),stream=stream.name,
                      stream_sha256=fingerprint,packets=len(packets),raw_seconds=len(raw)/2048,first_band_us=int(us[0]),
                      last_packet_band_us=int(us[-1]),bins=len(f),clipping_fraction=float(np.mean((raw==0)|(raw==65535)))))
        print('round',round_id,name[:6],len(f),'frames',round(time.monotonic()-stamp,1),'s',flush=True)
    assert np.all(counts==1),counts
    batch={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    np.savez_compressed(HERE/'windows.npz',**batch)
    write('audit.json',dict(records=records,distinct_sessions=len(sessions),accepted_prompts=len(events),
        manual_markers=sum(bool(e['manual']) for e in events),counts=counts.tolist(),classes=list(POSES)+['everyday'],
        excluded_prompts=ignored,chronological_overlap=0,duplicate_files=0,detected_packet_gaps=0,
        raw_seconds=sum(d['raw_seconds'] for d in records),evaluated_seconds=float(batch['valid'].sum()*.064),
        everyday_seconds_nominal=150,everyday_frames=int(batch['neg'].sum()),frozen_head=lock['hashes']['L'],
        teacher_sha256=read('frozen.json')['teacher'],input_scale=calib['selected_input_scale'],rotation=calib['selected_channel_rotation']))
    write('events.json',events)
if __name__=='__main__':prepare()
