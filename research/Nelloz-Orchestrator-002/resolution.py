import csv
import json
import math
import sys
import numpy as np
import torch

from bench import Dataset, Model
from extract import OUT, save, sha
from pilot import POSES, intervals, count_events, HOLD_FRAMES
from nelloz.hand_pose import HOLD
from evaluate import pooled_ap


@torch.inference_mode()
def dense_scores(dataset,model):
    rows=[]
    dense=[]
    for role,anchors in (("validation",dataset.val),("test",dataset.test)):
        # Compare endpoints on exactly the same interval. Onsets of each proxy
        # bin occur at bin end, when its full 64 ms evidence first exists.
        following=np.r_[np.diff(dataset.data["at"])==128,False]
        same=np.r_[np.diff(dataset.rec)==0,False]
        anchors=anchors[following[anchors]&same[anchors]]
        for batch in np.array_split(anchors,max(1,(len(anchors)+63)//64)):
            endpoint=(dataset.rawidx[batch,None]+np.arange(0,128,16)[None,:]).ravel()
            raw=dataset.raw[endpoint[:,None]+dataset.sample_offsets].reshape(-1,7,128,16)
            p,_=model(None,torch.from_numpy(raw))
            dense.append(p.sigmoid().numpy())
        rows.extend(anchors)
    return np.array(rows),np.concatenate(dense).reshape(-1,8,len(POSES))


def scrape(dataset,base,scores,stride,lim,folds=None):
    step=stride//8
    expected=np.repeat(dataset.labels[base],8//step,axis=0)
    actual=scores[:,::step].reshape(-1,len(POSES))
    ends=(dataset.data["at"][base]+128)//2
    idx=(ends//stride)[:,None]+np.arange(8//step)
    f=idx.ravel()
    canonical_record=dataset.rec[base]
    r=np.repeat(canonical_record,8//step)
    h=tuple(math.ceil(HOLD[label]/(stride/1000))+1 for label in POSES)
    assert len(f)==len(actual)
    counts=np.zeros((len(POSES),3),dtype=int)
    event_rows=[]
    delays=[]
    for rid in np.unique(r):
        use=r==rid
        parent=canonical_record==rid
        canonical_frames=dataset.frames[base][parent]
        for j,hold in enumerate(h):
            # Hold applied once at canonical resolution so support is identical
            # even if a faster decision schedule can detect shorter positives.
            target=intervals(dataset.labels[base][parent,j],canonical_frames,HOLD_FRAMES[j])
            target=ends[parent][np.searchsorted(canonical_frames,target)]
            pred=intervals(actual[use,j]>=lim[j],f[use],hold)*stride
            matched=count_events(pred[:,0],target,128)
            counts[j]+=matched[:3]
            delays.extend(matched[3])
            if folds=="test":
                event_rows.extend((int(rid),POSES[j],kind,int(t0),int(t1))
                                  for kind,data in (("target",target),("prediction",pred)) for t0,t1 in data)
    t,p,n=map(int,counts.sum(0))
    report={"TP":t,"FP":p,"FN":n,"F1":2*t/max(1,2*t+p+n),
            "false_events_per_hour":p*3600/(len(f)*stride*.001),
            "recall":t/max(1,t+n),"per_class_counts":dict(zip(POSES,counts.tolist())),
            "proxy_onset_offset_p50_ms":float(np.percentile(delays,50)) if delays else None,
            "proxy_onset_offset_p95_ms":float(np.percentile(delays,95)) if delays else None}
    if folds=="test":
        report["mAP_tie_grouped"]=pooled_ap(expected,actual,range(len(POSES)))
        with (OUT/f"R1-stride-{stride}-events.csv").open("w",encoding="utf-8",newline="") as stream:
            w=csv.writer(stream)
            w.writerow(("record_id","gesture","type","start_ms","end_ms"))
            w.writerows(event_rows)
    return report


def main():
    torch.set_num_threads(4)
    cache=OUT/"R1-dense-stride-scores.npz"
    replay="--replay" in sys.argv
    dataset=Dataset(not replay,raw_filename="raw-resolution.npy")
    path=OUT/"R1-head.pt"
    saved=torch.load(path,map_location="cpu",weights_only=True)
    model=Model("R1").eval()
    model.load_state_dict(saved["model"])
    lim=np.asarray(saved["limits"])
    if replay:
        with np.load(cache) as data:
            ids,dense=data["anchor_row"],data["scores"]
    else:
        ids,dense=dense_scores(dataset,model)
        np.savez_compressed(cache,anchor_row=ids,scores=dense,
                            anchors_samples=dataset.data["at"][ids],fold=dataset.fold[ids],
                            anchor_proxy_labels=dataset.labels[ids],offset_sample=np.arange(0,128,16))
    out=[]
    val=dataset.fold[ids]=="validation"
    for stride in (8,16,32,64):
        candidates=[]
        for offset in (-1.5,-1,-.5,0,.5,1,1.5,2,3,4,5,None):
            x=np.clip(lim,.000001,.999999)
            t=np.where(lim>1,1.01,1/(1+np.exp(-(np.log(x/(1-x))+(offset or 0))))) if offset is not None else np.ones(len(POSES))*1.01
            v=scrape(dataset,ids[val],dense[val],stride,t)
            candidates.append((offset,t,v))
        chosen=max((r for r in candidates if r[2]["false_events_per_hour"]<=1000),
                   key=lambda r:(r[2]["recall"],-r[2]["false_events_per_hour"]))
        test=scrape(dataset,ids[~val],dense[~val],stride,chosen[1],"test")
        out.append({"stride_ms":stride,"matched_validation_false_events_per_hour_budget":1000,
                    "checkpoint_sha256":sha(path),"thresholds":chosen[1].tolist(),"validation":chosen[2],"test":test,
                    "decision_anchor_bins":int((~val).sum())})
        save("temporal-resolution.json",out)


if __name__=="__main__":
    main()
