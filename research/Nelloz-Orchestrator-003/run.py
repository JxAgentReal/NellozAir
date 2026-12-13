import json, sys, time
from pathlib import Path
import numpy as np
from scipy.special import expit
from numpy.lib.stride_tricks import sliding_window_view

OUT=Path(__file__).resolve().parent
OLD=OUT.with_name("Nelloz-Orchestrator-002")
sys.path.insert(0,str(OLD))
from extract import manifest, save as unused
from pilot import POSES, metric, thresholds_for, sha
from bench import split_scores
from evaluate import pooled_ap
from memory_probe import dtw, scores

def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")

def main():
    rows=manifest()
    chunks=[dict(np.load(OLD/"native_features"/Path(r[1]).name)) for r in rows]
    with np.load(OLD/"R0_prior-evidence.npz") as p:
        base=dict(p)
    subjects=np.array([r[3] for r in rows])
    rec=base["record_id"]
    y=base["labels"]
    f=base["frame"]
    fold=base["fold"]
    for r,c in enumerate(chunks):
        assert np.array_equal(c["at"],base["anchor_sample"][rec==r])
    events=json.loads((OLD/"native-memory-event-manifest.json").read_text())
    ei=np.array([np.flatnonzero((rec==e["record"])&(base["anchor_sample"]==e["endpoint_sample"]-128))[0] for e in events])
    ey=np.array([e["label"] for e in events])
    ef=fold[ei]
    classes=np.array([POSES.index(k) for k in ("ring-tap","middle-snap")])
    support=[np.flatnonzero((ef=="validation")&(ey==c)) for c in classes]
    q=np.flatnonzero((ef=="test")&np.isin(ey,classes))
    assert min(map(len,support))>=20
    draws={k:[[np.random.default_rng(2027+j).permutation(s)[:k].tolist() for s in support] for j in range(10)] for k in (1,5,10,20)}
    save("few-shot-split.json",{"support_draws":draws,"query":q.tolist(),"classes":[POSES[c] for c in classes],"support_available":list(map(len,support))})
    audit={"input_task002":"Frozen vemg2pose predicted angles, native and interpolated variants; separate EMG branches.",
           "support_query_subject_overlap": sorted(set(subjects[rec[ei[ef=="validation"]]])&set(subjects[rec[ei[ef=="test"]]])),
           "recording_overlap":len(set(rec[ei[ef=="validation"]])&set(rec[ei[ef=="test"]])),
           "temporal_overlap_across_support_query":0,"stage_used_in_distance":False,
           "bias":"Exclusive positive event midpoint selected using proxy labels. Stage filters affect proxy eligibility. K20 cohort excludes peace.",
           "query_events":len(q),"within_person":None}
    save("audit.json",audit)
    result={}
    for name in ("actual","native","interp","nelloz_embedding"):
        if name=="nelloz_embedding":
            import torch
            from compare_meta_gesture_heads import load_head
            from extract import TEACHER
            model,_=load_head(TEACHER/"gesture-head.npz")
            torch.set_num_threads(2)
            a=torch.from_numpy(np.concatenate([c["interp"] for c in chunks]))
            with torch.inference_mode():
                z=model.encoder[:-1](torch.cat((a.flatten(1),a.diff(dim=1).flatten(1)),dim=-1)).numpy()
            x=z[:,None,:]
        else:
            x=np.concatenate([c[name] for c in chunks])
        x=x[ei]
        train=ef=="train"
        x=(x-x[train].mean((0,1)))/x[train].std((0,1)).clip(min=.001)
        ans={}
        for k,runs in draws.items():
            trial=[]
            for run in runs:
                d=np.stack([dtw(x[q],x[g]).min(1) for g in run],axis=1)
                v=classes[d.argmin(1)]
                trial.append({**scores(ey[q],v,classes),"predictions":v.tolist()})
            z=[a["macro_F1"] for a in trial]
            ans[k]={"mean_macro_F1":float(np.mean(z)),"support_draw_percentile_95":np.percentile(z,[2.5,97.5]).tolist(),"trials":trial}
        result[name]=ans
        save("matched-few-shot.json",result)
    # Training labels select templates; live windows use only arrival-indexed samples.
    # Reset dense history at excluded gaps, never use target event endpoints on the query stream.
    x=np.concatenate([c["native"][:,-1] for c in chunks])
    mu=x[fold=="train"].mean(0)
    sd=x[fold=="train"].std(0).clip(min=.001)
    x=(x-mu)/sd
    n=len(x)
    lengths=(4,7,10)
    proto=np.full((n,len(POSES)),np.inf,np.float32)
    warp=proto.copy()
    speed=np.zeros(n)
    coverage={}
    started=time.perf_counter()
    for length in lengths:
        valid=np.flatnonzero(np.r_[np.zeros(length-1,bool),
            (f[length-1:]-f[:n-length+1]==length-1)&(rec[length-1:]==rec[:n-length+1])])
        backed={j:np.intersect1d(ei[(ef=="train")&(ey==j)],valid) for j in range(len(POSES))}
        grid=np.linspace(0,length-1,4).round().astype(int)
        idx=valid[:,None]-length+1+grid
        v=x[idx]
        speed[valid]=np.maximum(speed[valid],np.linalg.norm(v[:,-1]-v[:,0],axis=1)/np.sqrt(x.shape[1]))
        for j,g in backed.items():
            coverage[POSES[j]]=max(coverage.get(POSES[j],0),len(g))
            if not len(g):
                continue
            g=np.random.default_rng(2027+j).permutation(g)[:8]
            t=x[g[:,None]-length+1+grid]
            proto[valid,j]=np.minimum(proto[valid,j],np.square(v-t.mean(0)).mean((1,2)))
            for start in range(0,len(v),2048):
                stop=start+2048
                d=dtw(v[start:stop],t).min(1)
                z=valid[start:stop]
                warp[z,j]=np.minimum(warp[z,j],d)
    compute=time.perf_counter()-started
    p0=base["probabilities"]
    p1=np.exp(-proto)
    p2=np.exp(-warp)
    val=fold=="validation"
    test=fold=="test"
    motion=speed>=np.quantile(speed[val],.50)
    proposal=p0>=np.minimum(base["limits"]*.70,.95)
    configs={"S0":p0,"S1":p1,"S2":p2,"S3":p2*proposal,"S4":p2*motion[:,None],"S5":np.sqrt(p2*p0)}
    output={}
    from pilot import intervals, HOLD_FRAMES
    gate={}
    for name,mask in (("S3",proposal),("S4",np.broadcast_to(motion[:,None],y.shape))):
        hits=total=0
        for r in np.unique(rec[test]):
            keep=rec==r
            for j,h in enumerate(HOLD_FRAMES):
                for lo,hi in intervals(y[keep,j],f[keep],h):
                    total+=1
                    hits+=bool(mask[keep,j][(f[keep]>=lo-2)&(f[keep]<=hi+2)].any())
        gate[name]={"proxy_events":total,"events_with_proposal":hits,"misses_from_no_proposal":total-hits}
    save("proposal-recall.json",gate)
    for name,p in configs.items():
        limits=np.asarray(base["limits"] if name=="S0" else thresholds_for(p[val],y[val])[0])
        count,per,ev,groups=metric(y[test],p[test],limits,f[test],rec[test])
        count["mAP"]=pooled_ap(y[test],p[test],range(len(POSES)))
        options=[]
        for shift in (-2,-1,-.5,0,.5,1,1.5,2,3,4,5,None):
            l=np.clip(limits,1e-6,1-1e-6)
            t=np.where(limits>1,1.01,expit(np.log(l/(1-l))+shift)) if shift is not None else np.ones(len(l))*1.01
            m=split_scores(y[val],p[val],t,f[val],rec[val])
            options.append((shift,m,t))
        curve=[]
        for budget in (0,60,300,1000,2500):
            shift,v,t=max((a for a in options if a[1]["false_events_per_hour"]<=budget),key=lambda a:(a[1]["recall"],-a[1]["false_events_per_hour"]))
            curve.append({"budget":budget,"validation":v,"test":split_scores(y[test],p[test],t,f[test],rec[test]),"thresholds":t.tolist()})
        np.savez_compressed(OUT/(name+"-predictions.npz"),scores=p,labels=y,record_id=rec,frames=f,fold=fold,thresholds=limits)
        save(name+"-events.json",ev)
        output[name]={"metrics":count,"per_class":per,"curve":curve}
        save("streaming.json",{"runs":output,"training_support":coverage,"duration_bins":lengths,"reference_sha256":sha(__import__("extract").TEACHER/"gesture-head.npz"),"combined_template_compute_seconds":compute,"anchors":n})

if __name__=="__main__":
    main()
