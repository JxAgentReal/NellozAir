import csv
from pathlib import Path
import sys
import numpy as np

from extract import OUT, BASE, manifest, read_bdf, save
from pilot import POSES, HOLD_FRAMES, intervals

NOVEL=np.array([POSES.index(k) for k in ("peace","ring-tap","middle-snap")])
KNOWN=np.array([i for i in range(len(POSES)) if i not in NOVEL])
SEED=2027


def build(native):
    pose=[]
    muscle=[]
    waveforms=[]
    rows=[]
    for r,(fold,path,stage,subject) in enumerate(manifest()):
        with np.load(path) as a:
            at,y,p=a["frame"],a["truth"],a["angles"].astype(np.float32)
        if native:
            with np.load(OUT/"native_features"/Path(path).name) as a:
                assert np.array_equal(a["at"],at)
                p=a["native"]
        emg,_=read_bdf(BASE/".fastpath/emg2pose-bdf"/(Path(path).stem+".bdf"))
        raw_ids={int(k):i for i,k in enumerate(at//128)}
        for g,hold in enumerate(HOLD_FRAMES):
            for start,end in intervals(y[:,g],at//128,hold):
                i=raw_ids[(int(start)+int(end))//2]
                if y[i].sum()!=1:
                    continue
                segment=emg[at[i]-768:at[i]+128].reshape(7,128,16)
                rms=np.sqrt((segment*segment).mean(1))
                wave=np.concatenate((np.log1p(rms),np.log1p(np.abs(np.diff(segment,axis=1)).mean(1))),axis=1)
                pose.append(p[i])
                muscle.append(wave)
                waveforms.append(segment.reshape(7,32,4,16).mean(axis=2).reshape(7,512))
                rows.append(dict(record=r,fold=fold,person=subject,gesture=POSES[g],label=g,
                                 endpoint_sample=int(at[i]+128),after_hold_start_ms=int(start)*64,
                                 end_ms=int(end)*64))
    return np.stack(pose),np.stack(muscle),np.stack(waveforms),rows


def standardized(x,train):
    return (x-x[train].mean(axis=(0,1)))/x[train].std(axis=(0,1)).clip(min=.001)


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1e-8)


def temporal_distance(x,y):
    delta=x[:,None]-y[None,:]
    return (delta*delta).mean(axis=(-1,-2))


def dtw(x,y):
    # One row per query and each template. Constrain paths to two frame shifts.
    dist=np.mean((x[:,None,:,None,:]-y[None,:,None,:,:])**2,axis=-1)
    m,n=dist.shape[-2:]
    cost=np.full((*dist.shape[:2],m+1,n+1),np.inf,dtype=np.float32)
    cost[:,:,0,0]=0
    for i in range(1,m+1):
        for j in range(max(1,i-2),min(n,i+2)+1):
            cost[:,:,i,j]=dist[:,:,i-1,j-1]+np.minimum(np.minimum(cost[:,:,i-1,j],cost[:,:,i,j-1]),cost[:,:,i-1,j-1])
    return cost[:,:,-1,-1]/(m+n)


def scores(truth,pred,labels):
    per={}
    matrix=[]
    for label in labels:
        tp=int(((truth==label)&(pred==label)).sum())
        fp=int(((truth!=label)&(pred==label)).sum())
        fn=int(((truth==label)&(pred!=label)).sum())
        per[POSES[label]]={"TP":tp,"FP":fp,"FN":fn,"F1":2*tp/max(1,2*tp+fp+fn)}
        matrix.append([int(((truth==label)&(pred==other)).sum()) for other in labels])
    return {"macro_F1":float(np.mean([r["F1"] for r in per.values()])),
            "accuracy":float((truth==pred).mean()),"per_class":per,"confusion":matrix,"query_events":len(truth),
            **{k:sum(r[k] for r in per.values()) for k in ("TP","FP","FN")}}


def classify(mode,pose,raw,waves,q,groups,labels):
    if mode=="angle_temporal_prototype":
        dist=temporal_distance(pose[q],np.stack([pose[g].mean(0) for g in groups]))
    elif mode=="raw_emg_envelope_prototype":
        dist=temporal_distance(raw[q],np.stack([raw[g].mean(0) for g in groups]))
    elif mode=="raw_emg_waveform_prototype":
        dist=temporal_distance(waves[q],np.stack([waves[g].mean(0) for g in groups]))
    elif mode=="hybrid_temporal_prototype":
        a=temporal_distance(pose[q],np.stack([pose[g].mean(0) for g in groups]))
        b=temporal_distance(raw[q],np.stack([raw[g].mean(0) for g in groups]))
        dist=(a+b)*.5
    elif mode=="nearest_neighbor_motion_embedding":
        qf=unit(pose[q].reshape(len(q),-1))
        dist=np.stack([(1-qf@unit(pose[g].reshape(len(g),-1)).T).min(1) for g in groups],axis=1)
    else:
        dist=np.stack([dtw(pose[q],pose[g]).min(1) for g in groups],axis=1)
    return labels[dist.argmin(1)]


def main():
    native="--native" in sys.argv
    prefix="native-" if native else ""
    pose,raw,waves,rows=build(native)
    fold=np.array([r["fold"] for r in rows])
    y=np.array([r["label"] for r in rows])
    train=(fold=="train")&np.isin(y,KNOWN)
    pose=standardized(pose,train)
    pose=np.concatenate((pose,np.diff(pose,axis=1,prepend=pose[:,:1])*.5),axis=-1)
    raw=standardized(raw,train)
    waves=standardized(waves,train)
    modes=("angle_temporal_prototype","DTW_2_frame_band","nearest_neighbor_motion_embedding",
           "raw_emg_envelope_prototype","raw_emg_waveform_prototype","hybrid_temporal_prototype")
    save(prefix+"memory-event-manifest.json",rows)
    np.savez_compressed(OUT/(prefix+"memory-motion-features.npz"),angle=pose,emg=raw,waveform_500hz=waves,labels=y,fold=fold)
    trials={}
    reports={k:{} for k in modes}
    pred_raw=[]
    for experiment in ("zero_calibration",1,5,10,20,50):
        is_zero=experiment=="zero_calibration"
        candidates=KNOWN if is_zero else NOVEL
        source="train" if is_zero else "validation"
        available={j:np.flatnonzero((fold==source)&(y==j)) for j in candidates}
        k=1 if is_zero else experiment
        eligible=np.array([j for j in candidates if len(available[j])>=k and ((fold=="test")&(y==j)).any()])
        query=np.flatnonzero((fold=="test")&np.isin(y,eligible))
        draws=[]
        for i in range(1 if is_zero else 8):
            rng=np.random.default_rng(SEED+i)
            # Cap zero-calibration memory uniformly for all methods.
            draws.append([rng.choice(available[j],min(50,len(available[j])) if is_zero else k,replace=False) for j in eligible])
        trials[str(experiment)]={"order":[POSES[j] for j in eligible],"query_event_ids":query.tolist(),
                                "support_event_ids":[[r.tolist() for r in draw] for draw in draws]}
        for mode in modes:
            stats=[]
            if len(eligible)>=2:
                for i,groups in enumerate(draws):
                    pred=classify(mode,pose,raw,waves,query,groups,eligible)
                    pred_raw.extend((str(experiment),mode,i,int(q),int(predicted)) for q,predicted in zip(query,pred,strict=True))
                    stats.append(scores(y[query],pred,eligible))
            summary={"available_support":{POSES[j]:len(n) for j,n in available.items()},
                     "eligible": [POSES[j] for j in eligible], "trials":stats,
                     "macro_F1_mean":float(np.mean([r["macro_F1"] for r in stats])) if stats else None}
            reports[mode][str(experiment)]=summary
    save(prefix+"memory-results.json",{"cross_subject":reports,"personal_few_shot":None,
                               "limitations":["Temporal EMG features are log-RMS and absolute difference from native 16-channel recordings.",
                                              "Waveform prototypes retain signed native EMG averaged in four-sample bins (500 Hz).",
                                              "Queries are presegmented proxy-positive clips. No continuous false-activation claim.",
                                              "Pose uses native ordered 16-channel inputs." if native else
                                              "Pose is the historical prefix-only 8-to-16 checkpoint input branch."]})
    save(prefix+"memory-support-manifest.json",trials)
    with (OUT/(prefix+"memory-predictions.csv")).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("K","method","trial","query_event_id","predicted"))
        writer.writerows(pred_raw)


if __name__=="__main__":
    main()
