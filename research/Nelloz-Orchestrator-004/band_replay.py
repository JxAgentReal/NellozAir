"""One replay per historical beat round. Pass --prepare to extract or --score after freezing research models."""
from scaling import *
from benchmark_meta_band import band_signal,recordings
from benchmark_meta_pose import decode_causal,expand_electrodes,load_reference,WINDOW
from nelloz.hand_features import trace
from gesture_replay_metrics import HOLD_FRAMES, intervals
base=PROJECT.parents[3]/'2026-12-04'
legacy=base/'download-von-nelloz-neural-b-and'/'work'
sys.path.insert(0,str(base/'new-chat'/'work'/'Nelloz-Neural-Trainingsstudio-1.1'))
from studio_semg import BandCapture
def extract(model,raw,scale,rotation):
    # Fixed schedule from the beginning of each capture, never reset at a gesture.
    wave=band_signal(raw)
    channels=expand_electrodes(np.roll(wave,rotation,axis=-1)*np.float32(scale))
    n=(WINDOW-model.left_context)//128
    stride=(n-6)*128
    starts=np.arange(0,len(wave)-model.left_context-7*128+1,stride)
    chunks=np.stack([np.pad(channels[i:i+WINDOW],((0,max(0,int(i+WINDOW-len(wave)))),(0,0))) for i in starts])
    p=decode_causal(model,chunks)[:,:n*128].reshape(len(starts),n,128,20)
    angles=np.median(p,axis=2)
    a=np.lib.stride_tricks.sliding_window_view(angles,7,axis=1).transpose(0,1,3,2).reshape(-1,7,20)
    at=(starts[:,None]+model.left_context+128*np.arange(6,n)).ravel()
    valid=at+128<=len(wave)
    x=features(a[valid],at[valid],trace(channels,2000))
    return x,(at[valid]+128)/2.
def prepare(role='test'):
    split=json.loads((ARCH.parent/'fist-meta-seed612.json').read_text(encoding='utf8'))
    calib=json.loads((TEACHER/'meta-real-band.json').read_text(encoding='utf8'))
    assert role in ('train','test')
    assert not set(split['training_rounds']) & set(split['test_rounds'])
    prot={'training_rounds':[],'test_rounds':split['test_rounds' if role=='test' else 'training_rounds']}
    examples,captures=recordings(legacy/'nelloz-training'/'fist',prot,legacy/'studio-bluez')
    model=load_reference(TEACHER)
    parts=[]
    for i,r in enumerate(prot['test_rounds']):
        rr=sorted([(t,k) for _,run,k,t in examples if r==run])
        t0=rr[0][0]-2200; end=rr[-1][0]+1250
        count=round((end-t0)*2.048)
        failed=[]
        for frames,clocks in captures:
            if clocks[0]>t0 or clocks[-1]<end:continue
            try:
                raw=np.asarray(BandCapture.slice(frames,t0,count),dtype='f')
            except ValueError as exc:
                failed.append(str(exc));continue
            break
        else:raise ValueError((r,failed))
        x,ms=extract(model,raw,calib['selected_input_scale'],calib['selected_channel_rotation'])
        ids=np.full(len(ms),-1,dtype='i4')
        labels=ids.copy()
        for j,(cue,k) in enumerate(rr):
            mask=((ms+t0-cue)>=250)&((ms+t0-cue)<=1100)
            ids[mask]=i*len(rr)+j;labels[mask]=k
        parts.append((x,ms,ids,labels,np.full(len(ms),i,dtype='i4')))
        print('historical band round',i,'frames',len(ms),'cues',len(rr),'kept',len(np.unique(ids[ids>=0])),flush=True)
    target='band_features.npz' if role=='test' else 'band_training.npz'
    np.savez(OUT/target,**dict(zip(['x','ms','cue','labels','round'],map(np.concatenate,zip(*parts)))))
def score():
    lock=read('locked.json')
    with np.load(OUT/'band_features.npz') as z:
        x=tensor(z['x']);y=z['labels'];cue=z['cue'];rec=z['round']
    keep=y>=0
    predictions={};report={}
    for name in lock['models']:
        if name in lock['ensembles']:
            p=np.mean([predictions[m] for m in lock['ensembles'][name]],axis=0)
            if name=='SML-stable':stabilize(p,np.arange(len(y))+rec*100000)
        else:
            net,_=load(name)
            p=predict(net,x)
        predictions[name]=p
        th=lock['thresholds'][name]
        # Score against prompt cores only. These are cue alignments, not gesture onset labels.
        ap={POSES[col]:average_precision(y[keep]==target,p[keep,col],False)[0] for col,target in [(2,1),(3,2)]}
        starts=[];byclass={}
        frame=np.arange(len(y))+rec*100000
        for col,pose in enumerate(POSES):
            if pose in ('grip','spread','curl-flow','extend-flow'):continue
            held=intervals(p[:,col]>=th[col],frame,HOLD_FRAMES[col])
            idx=np.searchsorted(frame,held[:,0])
            unrelated=cue[idx][cue[idx]>=0]
            byclass[pose]=len(unrelated);starts.extend(unrelated.tolist())
        report[name]=dict(cue_core_AP=ap,unprompted_onsets=byclass,cues_with_other_onsets=len(set(starts)))
    np.savez(OUT/'band_replay_scores.npz',**predictions)
    write('band_replay.json',dict(rounds=len(np.unique(rec)),cues=len(np.unique(cue[keep])),total_bins=len(y),
          scored_bins=int(keep.sum()),models=report,protocol='Historical test rounds. Contiguous 8-channel band replay, no fresh calibration. Original rotation and scale from prior work. Evaluate only 250-1100 ms after prompts. Rest is background. Fist maps to grip, open maps to spread as proxies. Count other held onsets except natural transitions curl/extend. No OS actions. No independent event labels. No tuning.'))
if __name__=='__main__':
    if sys.argv[1]=='--prepare':prepare()
    elif sys.argv[1]=='--train-features':prepare('train')
    elif sys.argv[1]=='--score':score()
