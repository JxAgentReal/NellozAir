"""Evaluation only. No user training or calibration. Public weights frozen, fixed channel/gain assumption."""
from pose import *
sys.path[:0]=[str(cache/'emg2pose-teacher/deps'),str(cache.parent/'training'),str(cache.parent)]
from benchmark_meta_pose import PackedLstm,decode_causal,expand_electrodes,load_reference,WINDOW
from benchmark_meta_band import band_signal
from collections import Counter
import hashlib
data=(Path(__file__).resolve().parents[2]/'local/training/gestures13/train').parent
m=load_reference(cache/'emg2pose-teacher')
lstm=PackedLstm(m.decoder)
state=torch.load(here/'pose193.pt',weights_only=True)
assert len(state['users'])==193
head=Head();head.load_state_dict(state['state']);head.eval()
scale=np.float32(.20)
thr=np.array([v['threshold'] for v in json.load(open(here/'pose_scores.json'))['classes'].values()])
doc80=json.load(open(here.parent/'round80/manifest.json'))['documents']
doc100=json.load(open(here.parent/'round100/manifest.json'))['documents']
def load(d):
    folder=data/('check' if d['group']=='check' else 'continuation')
    raw=(folder/d['stream']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==d['raw_sha256']
    return [json.loads(l) for l in raw.splitlines()]
streams=[];preds=[]
for d in doc80:
    if d['group']!='check':continue
    doc=json.load(open(data/'check'/d['name']))
    truth=[(c['timing']['first_sample_band_us']/1e6+.8,classes.index(c['id'])) for c in doc['cues'] if c['confirmed']]
    rows=load(d)
    if d['breaks']:
        skip=max(d['breaks'])
        assert skip<192 and rows[skip]['band_timestamp_us']/1e6<min(t for t,_ in truth)
        rows=rows[skip:]
    streams.append((d['name'],rows,truth,False))
rs={r['sequence']:r for d in doc100 if d.get('daily') for r in load(d)}
streams.append(('daily',[rs[k] for k in sorted(rs)],[],True))
report=dict(labels=classes,weight_sha=hashlib.sha256((here/'pose193.pt').read_bytes()).hexdigest(),gain=float(scale),rotation=0,thresholds=thr.tolist(),events=[],prompts=0,TP=0,FP=0,FN=0,daily_fp=0,daily_seconds=0,streams=[])
@torch.no_grad()
def infer(a):
    emg=band_signal(a).astype('f')*scale
    step=((WINDOW-m.left_context)//128-6)*128
    ticks=[];prob=[]
    for start in range(0,len(emg),step*12):
        ids=[t for t in range(start,min(len(emg),start+12*step),step) if t+m.left_context+896<=len(emg)]
        if not ids:break
        x=np.stack([np.pad(emg[t:t+WINDOW],((0,max(0,t+WINDOW-len(emg))),(0,0))) for t in ids])
        poses=decode_causal(m,expand_electrodes(x),stepper=lstm)
        for t,z in zip(ids,poses):
            bins=min(len(z),len(emg)-t-m.left_context)//128
            b=np.median(z[:bins*128].reshape(-1,128,20),axis=1)
            w=np.lib.stride_tricks.sliding_window_view(b,7,axis=0).transpose(0,2,1)
            ticks.extend((t+m.left_context+np.arange(7,bins+1)*128)/2000)
            prob.append(head(torch.tensor(w.copy())).sigmoid().numpy())
    return np.asarray(ticks),np.vstack(prob)
for name,rows,truth,daily in streams:
    seq=np.array([r['sequence'] for r in rows]);clock=np.array([r['band_timestamp_us'] for r in rows])
    assert (np.diff(seq)==1).all() and (abs(np.diff(clock)-7812.5)<2500).all()
    x=np.array([r['samples'] for r in rows],dtype='f').reshape(-1,8)
    ticks,q=infer(x)
    assert np.allclose(np.diff(ticks),.064)
    t=ticks+clock[0]/1e6
    preds.append((t,q,np.full(len(t),len(preds),'i2')))
    if daily:report['daily_seconds']=len(t)*.064
    report['streams'].append(dict(name=name,truth=truth,seconds=len(t)*.064))
    report['prompts']+=len(truth)
    used=set();prev=last=None;block=-1.
    for s,a in zip(t,q):
        k=int(np.argmax(a/thr))
        if a[k]<thr[k]:k=None
        if k!=last:last=None
        fire=k is not None and k==prev and k!=last and s>=block
        prev=k
        if not fire:continue
        last=k;block=s+1.7
        j=next((i for i,(start,c) in enumerate(truth) if i not in used and 0<=s-start<=2.125),None)
        if j is not None:used.add(j)
        hit=j is not None and truth[j][1]==k
        report['TP' if hit else 'FP']+=1
        report['daily_fp']+=int(daily)
        report['events'].append(dict(stream=name,t=s,label=classes[k],hit=hit))
    print(name,len(truth),report['TP'],report['FP'],flush=True)
report['FN']=report['prompts']-report['TP']
print(report['daily_fp'],report['daily_seconds'])
np.savez_compressed(here/'band_eval.npz',**dict(zip(('t','prediction','stream'),map(np.concatenate,zip(*preds)))))
(here/'band_eval.json').write_text(json.dumps(report,indent=2))
