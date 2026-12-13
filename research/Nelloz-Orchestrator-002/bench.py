import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from extract import OUT, OLD, BASE, TEACHER, manifest, read_bdf, save, sha
from pilot import POSES, metric, CausalHead, thresholds_for, results, macro_ap, HOLD_FRAMES, intervals, count_events
from compare_meta_gesture_heads import load_head
from evaluate import pooled_ap, bootstrap

CONFIG=json.loads((OUT/"protocol.json").read_text())
SEED=CONFIG["seed"]
ARMS=("R1","R2","R3","R4","R5","R6","I1","I2","I3")


class Dataset:
    def __init__(self,native=True,raw_filename="raw-matrix.npy"):
        self.files=manifest()
        self.stage=[]
        self.raw=[]
        maps=[]
        groups={}
        person=[]
        offset=0
        energy=np.zeros(16)
        count=0
        for i,(fold,filename,stage,subject) in enumerate(self.files):
            key=Path(filename).stem
            with np.load(filename) as p:
                row={"at":p["frame"],"labels":p["truth"],"interp":p["angles"].astype(np.float32)}
            if native:
                cached=OUT/"native_features"/(key+".npz")
                with np.load(cached) as p:
                    row.update({name:p[name] for name in ("actual","native","retained","latent")})
                raw,_=read_bdf(BASE/".fastpath/emg2pose-bdf"/(key+".bdf"))
                if fold=="train":
                    energy+=np.square(raw,dtype=np.float64).sum(0)
                    count+=len(raw)
                self.raw.append(raw)
                maps.extend(row["at"]+offset)
                offset+=len(raw)
            for name,array in row.items():
                groups.setdefault(name,[]).append(array)
            self.stage.extend([fold]*len(row["at"]))
            person.extend([subject]*len(row["at"]))
        self.data={k:np.concatenate(v) for k,v in groups.items()}
        self.frames=self.data["at"]//128
        self.rec=np.repeat(np.arange(len(self.files)),[len(a) for a in groups["at"]])
        self.fold=np.asarray(self.stage)
        self.people=np.asarray(person)
        self.labels=self.data["labels"].astype(bool)
        self.train=np.flatnonzero(self.fold=="train")
        self.val=np.flatnonzero(self.fold=="validation")
        self.test=np.flatnonzero(self.fold=="test")
        if native:
            path=OUT/raw_filename
            mem=np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,shape=(offset,16))
            scale=np.sqrt(energy/count).astype(np.float32).clip(min=1e-8)
            offset=0
            for raw in self.raw:
                mem[offset:offset+len(raw)]=raw/scale
                offset+=len(raw)
            mem.flush()
            del self.raw
            self.raw=mem
            self.rawidx=np.array(maps,np.int64)
            self.sample_offsets=np.arange(-768,128,dtype=np.int64)
            self.raw_scale=scale

    def emg(self,ids,channels=16,hold_update=128):
        ts=self.rawidx[ids,None]+self.sample_offsets
        x=self.raw[ts].reshape(len(ids),7,128,16)
        if channels==8:
            x=x[:,:,:,::2].copy()
        return torch.from_numpy(x)


class RawEncoder(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.conv=nn.Conv1d(channels,24,kernel_size=17,stride=8,padding=0)
        self.proj=nn.Linear(48,40)

    def forward(self,emg):
        # Each token consists solely of its 128 available native time samples.
        n,t,s,c=emg.shape
        x=emg.reshape(n*t,s,c).transpose(1,2)
        x=self.conv(F.pad(x,(9,0))).reshape(n,t,24,-1)
        x=torch.cat((x.mean(-1),x.square().mean(-1).clamp(min=1e-8).sqrt()),-1)
        return F.gelu(self.proj(x))


class Model(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.raw=RawEncoder(8 if arm=="I3" else 16) if arm in ("R1","R2","R6","I3") else None
        self.pose=nn.Linear(168,40) if arm not in ("R1","R2","I3") else None
        self.fuse=nn.Linear(80,40) if arm=="R6" else None
        self.gru=nn.GRU(40,38,batch_first=True) if arm=="R2" else None
        self.tcn=(nn.Sequential(nn.Conv1d(40,40,3),nn.GELU(),
                 nn.Conv1d(40,40,3,dilation=2),nn.GELU()) if not self.gru else None)
        self.out=nn.Linear(38 if self.gru else 40,len(POSES))
        self.joints=nn.Linear(40,20) if arm=="I3" else None

    def forward(self,x,raw):
        z=self.raw(raw) if self.raw else None
        if self.pose:
            d=torch.diff(x,dim=1,prepend=x[:,:1])
            x=F.gelu(self.pose(torch.cat((x,d),dim=-1)))
            z= x if z is None else F.gelu(self.fuse(torch.cat((x,z),dim=-1)))
        h=self.tcn(z.transpose(1,2))[:,:,0] if self.tcn else self.gru(z)[0][:,-1]
        return self.out(h), self.joints(h) if self.joints else None


def input_arm(d,arm):
    if arm in ("R1","R2","I3"):
        return None,{}
    if arm=="R5":
        x=np.concatenate((d.data["native"],d.data["latent"]),axis=-1)
    else:
        x=d.data[{"R3":"native","R4":"latent","R6":"native","I1":"retained","I2":"interp"}[arm]]
    train=x[d.train]
    mu=train.mean((0,1))
    sd=train.std((0,1)).clip(min=.001)
    out=torch.from_numpy(np.pad((x-mu)/sd,((0,0),(0,0),(0,84-x.shape[-1]))))
    return out,{"mean":torch.tensor(mu),"sd":torch.tensor(sd)}


def split_scores(y,p,threshold,frames,rec):
    counts=np.zeros((len(POSES),3),dtype=int)
    for r in np.unique(rec):
        idx=rec==r
        f=frames[idx]
        yy=y[idx]
        pp=p[idx]>=threshold
        for i,hold in enumerate(HOLD_FRAMES):
            a=intervals(pp[:,i],f,hold)
            b=intervals(yy[:,i],f,hold)
            counts[i]+=count_events(a[:,0],b,2)[:3]
    tp,fp,fn=map(int,counts.sum(0))
    return {"TP":tp,"FP":fp,"FN":fn,"F1":2*tp/max(1,2*tp+fp+fn),
            "false_events_per_hour":fp*3600/(.064*len(y)),"recall":tp/max(1,tp+fn)}


def get_curve(d,p,initial):
    def ratio(shift):
        # Apply common offset in logit space while keeping disabled classes off.
        x=np.clip(initial,.000001,.999999)
        z=np.log(x/(1-x))+shift
        return np.where(initial>1,1.01,1/(1+np.exp(-z)))
    def evt(idx,t):
        return split_scores(d.labels[idx],p[idx],t,d.frames[idx],d.rec[idx])
    thresholds=[(float(i),ratio(i)) for i in np.linspace(-2,5,24)]+[(None,np.ones(len(POSES))*1.01)]
    val=[(shift,t,evt(d.val,t)) for shift,t in thresholds]
    test_sweep=[evt(d.test,t) for _,t,_ in val]
    selected=[]
    for target in CONFIG["operating_targets_false_events_per_hour"]:
        shift,t,m=max((r for r in val if r[2]["false_events_per_hour"]<=target),
                      key=lambda row:(row[2]["recall"],-row[2]["false_events_per_hour"]))
        selected.append({"validation_fp_per_hour_budget":target,"logit_offset":shift,
                         "validation":m,"test":evt(d.test,t),"thresholds":t.tolist()})
    return {"validation_sweep":[{"offset":k,**m} for k,_,m in val],
            "fixed_grid_test_sweep":[{"offset":k,**m} for (k,_,_),m in zip(val,test_sweep,strict=True)],
            "matched_validation_budgets":selected}


def emit(d,arm,p,limits,parameters,checkpoint,elapsed,config=None,joints=None):
    i=d.test
    counts,classes,events,groups=metric(d.labels[i],p[i],limits,d.frames[i],d.rec[i])
    counts["mAP_tie_grouped"]=pooled_ap(d.labels[i],p[i],range(len(POSES)))
    path=OUT/(arm+"-evidence.npz")
    np.savez_compressed(path,probabilities=p,labels=d.labels,record_id=d.rec,frame=d.frames,
                        anchor_sample=d.data["at"],fold=d.fold,limits=limits,
                        joints=joints if joints is not None else np.empty((0,20)))
    with (OUT/(arm+"-events.csv")).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(("record_id","gesture","type","start_ms","end_ms"))
        w.writerows(events)
    row={"id":arm,"metrics":counts,"per_class":classes,"static_dynamic":groups,
         "parameters":parameters,"checkpoint_path":str(checkpoint),"checkpoint_sha256":sha(checkpoint),
         "wall_seconds":elapsed,"config":config or {},"raw_predictions":str(path),
         "event_csv":str(OUT/(arm+"-events.csv")),
         "subject_bootstrap_mAP_95pct":bootstrap(d.labels[i],p[i],d.people[i],100)}
    save(arm+"-curve.json",get_curve(d,p,np.asarray(limits)))
    save(arm+".json",row)
    print(arm,counts,flush=True)


def baseline(d):
    for arm,ck in (("R0",TEACHER/"causal-gesture-head.npz"),("R0_prior",TEACHER/"gesture-head.npz")):
        start=perf_counter()
        model,limits=load_head(ck)
        with torch.inference_mode():
            p=torch.cat([model(x).sigmoid() for x in torch.from_numpy(d.data["interp"]).split(2048)]).numpy()
        emit(d,arm,p,limits,sum(p.numel() for p in model.parameters()),ck,perf_counter()-start,
             {"threshold_source":"Stored historical thresholds", "input":"Task 001 causal 8-to-16 predicted angles"})


def fit(d,arm):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    model=Model(arm)
    x,norm=input_arm(d,arm)
    target=torch.from_numpy(d.labels.astype(np.float32))
    w=(len(d.train)/target[d.train].sum(0).clamp(min=1)).pow(.40).clamp(1,18)
    budget=CONFIG["budget"]
    opt=torch.optim.AdamW(model.parameters(),lr=budget["learning_rate"])
    start=perf_counter()
    def pred(ids):
        raw=d.emg(ids,8 if arm=="I3" else 16) if model.raw else None
        return model(x[ids] if x is not None else None,raw)
    @torch.inference_mode()
    def infer(ids):
        model.eval()
        scores=[]
        angles=[]
        for batch in np.array_split(ids,max(1,(len(ids)+511)//512)):
            out,joint=pred(batch)
            scores.append(out.sigmoid().numpy())
            if joint is not None:
                angles.append(joint.numpy())
        return np.concatenate(scores),np.concatenate(angles) if angles else None
    best=None
    for epoch in range(budget["epochs"]):
        model.train()
        for _ in range(budget["updates_per_epoch"]):
            ids=rng.choice(d.train,budget["batch_size"],replace=False)
            opt.zero_grad()
            logits,joint=pred(ids)
            loss=F.binary_cross_entropy_with_logits(logits,target[ids],pos_weight=w)
            if joint is not None:
                loss=loss+.5*F.smooth_l1_loss(joint,torch.from_numpy(d.data["actual"][ids,-1]))
            loss.backward()
            opt.step()
        p,_=infer(d.val)
        ap=pooled_ap(d.labels[d.val],p,range(len(POSES)))
        if best is None or ap>best[0]:
            best=(ap,epoch+1,{k:v.detach().clone() for k,v in model.state_dict().items()})
    model.load_state_dict(best[2])
    p,joints=infer(np.arange(len(d.labels)))
    limits,_=thresholds_for(p[d.val],d.labels[d.val])
    ck=OUT/(arm+"-head.pt")
    torch.save({"model":best[2],"normalization":norm,"raw_scale":torch.from_numpy(d.raw_scale),"limits":limits,"arm":arm},ck)
    emit(d,arm,p,np.array(limits),sum(p.numel() for p in model.parameters()),ck,perf_counter()-start,
         {"selected_epoch":best[1],"validation_mAP":best[0],"parity":"Same optimizer steps and underlying samples; architecture-specific parameter and FLOP totals differ."},joints)


def pose_error(d):
    mask=d.fold=="test"
    actual=d.data["actual"][:,-1]
    consecutive=mask[1:]&mask[:-1]&(d.rec[1:]==d.rec[:-1])&(np.diff(d.data["at"])==128)
    summary={}
    assets={"I0":d.data["native"][:,-1],"I1":d.data["retained"][:,-1],"I2":d.data["interp"][:,-1]}
    if (OUT/"I3-evidence.npz").exists():
        with np.load(OUT/"I3-evidence.npz") as p:
            assets["I3"]=p["joints"]
    for tag,estimate in assets.items():
        err=estimate-actual
        ve=np.diff(err,axis=0)[consecutive]/.064
        summary[tag]={"MAE_by_joint_rad":np.abs(err[mask]).mean(0).tolist(),
                      "mean_MAE_rad":float(np.abs(err[mask]).mean()),
                      "velocity_MAE_by_joint_rad_s":np.abs(ve).mean(0).tolist(),
                      "mean_velocity_MAE_rad_s":float(np.abs(ve).mean()),
                      "test_anchors":int(mask.sum()),"valid_consecutive_pairs":int(consecutive.sum())}
    save("pose-error.json",summary)


if __name__=="__main__":
    torch.set_num_threads(4)
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline",action="store_true")
    parser.add_argument("--arms",nargs="*",default=ARMS)
    opts=parser.parse_args()
    data=Dataset(not opts.baseline)
    if opts.baseline:
        baseline(data)
    else:
        pose_error(data)
        for arm in opts.arms:
            if not (OUT/(arm+".json")).exists():
                fit(data,arm)
        pose_error(data)
