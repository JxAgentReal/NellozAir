import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from pilot import POSES, OUT, SEED, HOLD_FRAMES, intervals, write

NOVEL_NAMES=("peace","ring-tap","middle-snap")
NOVEL=np.array([POSES.index(k) for k in NOVEL_NAMES])
KNOWN=np.array([i for i in range(len(POSES)) if i not in NOVEL])


def examples():
    rows=[]
    all_x=[]
    manifest=json.loads((OUT/"split_manifest.json").read_text())["records"]
    for r,(fold,path,stage,person) in enumerate(manifest):
        pack=np.load(path)
        p=pack["angles"].astype(np.float32)
        y=pack["truth"]
        frames=pack["frame"]//128
        by_frame={int(k): i for i,k in enumerate(frames)}
        for gesture,hold in enumerate(HOLD_FRAMES):
            for start,end in intervals(y[:,gesture],frames,hold):
                center=(int(start)+int(end))//2
                i=by_frame[center]
                if y[i].sum()!=1:
                    continue
                x=p[i]
                all_x.append(np.concatenate([x.ravel(),np.diff(x,axis=0).ravel()]))
                rows.append(dict(record=r,fold=fold,person=person,label=gesture,frame=center,
                                 start_ms=int(start)*64,end_ms=int(end)*64,
                                 novel_in_context=bool(y[max(0,i-6):i+1, NOVEL].any())))
    return np.array(all_x,np.float32),rows


def normalize(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1e-8)


def scores(y,p,classes):
    per={}
    for j in classes:
        tp=((y==j)&(p==j)).sum()
        n=(y==j).sum()
        fp=((y!=j)&(p==j)).sum()
        per[POSES[j]]={"n":int(n),"F1":float(2*tp/(n+tp+fp)) if n else None}
    return {"accuracy":float((y==p).mean()),"macro_F1":float(np.mean([v["F1"] for v in per.values()
                                                                      if v["F1"] is not None])),
            "n":len(y),"per_class":per}


def auroc(y,x):
    pos=y.sum()
    neg=len(y)-pos
    return float((rankdata(x)[y].sum()-pos*(pos+1)/2)/(pos*neg)) if pos and neg else None


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    x,rows=examples()
    y=np.array([r["label"] for r in rows])
    fold=np.array([r["fold"] for r in rows])
    people=np.array([r["person"] for r in rows])
    valid_people=sorted(set(people[fold=="validation"]))
    train=(fold=="train")&np.isin(y,KNOWN)&~np.array([r["novel_in_context"] for r in rows])
    val=fold=="validation"
    test=fold=="test"
    val_cal=val&np.isin(people,valid_people[::2])
    val_support=val&~val_cal
    mean=x[train].mean(0)
    sd=x[train].std(0).clip(min=.001)
    x=(x-mean)/sd
    model=nn.Sequential(nn.Linear(x.shape[1],96),nn.GELU(),nn.Linear(96,32))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    xt=torch.from_numpy(x)
    rng=np.random.default_rng(SEED)
    poses=[k for k in KNOWN if (train&(y==k)).any()]
    train_ids=[np.flatnonzero(train&(y==k)) for k in poses]
    for _ in range(250):
        batch=np.concatenate([rng.choice(ids,8,replace=len(ids)<8) for ids in train_ids])
        labels=torch.tensor(y[batch])
        z=F.normalize(model(xt[batch]),dim=-1)
        similarity=(z@z.T)/.12
        diag=torch.eye(len(z),dtype=torch.bool)
        positive=(labels[:,None]==labels[None,:])&~diag
        log_prob=similarity-similarity.masked_fill(diag,-torch.inf).logsumexp(1,keepdim=True)
        loss=-((log_prob*positive).sum(1)/positive.sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.inference_mode():
        learned=F.normalize(model(xt),dim=-1).numpy()
    torch.save({"projection":model.state_dict(),"mean":torch.tensor(mean),"std":torch.tensor(sd)},OUT/"contrastive-projection.pt")
    np.savez_compressed(OUT/"motion-embeddings.npz",learned=learned,untrained=normalize(x),labels=y,fold=fold)
    write("embedding_event_manifest.json",rows)
    write("embedding_config.json",{"seed":SEED,"steps":250,"temperature":.12,"novel":list(NOVEL_NAMES),
          "train_class_batch":8,"optimizer":"AdamW","learning_rate":.002,"calibration_people":valid_people[::2],
          "support_people":valid_people[1::2]})
    result={}
    support_draws={}
    for name,z in (("standardized_angles",normalize(x)),("supervised_contrastive",learned)):
        proto=normalize(np.stack([z[ids].mean(0) for ids in train_ids]))
        sim=z@proto.T
        nearest=np.array(poses)[sim.argmax(1)]
        conf=sim.max(1)
        known_test=test&np.isin(y,poses)
        known_val=val_cal&np.isin(y,poses)
        threshold=float(np.quantile(conf[known_val],.05))
        unknown=np.isin(y,NOVEL)
        novel_test=test&unknown
        uv=test&(np.isin(y,poses)|unknown)
        unknown_stats={"AUROC":auroc(unknown[uv],-conf[uv]),"threshold_cosine":threshold,
                       "unknown_rejection_rate":float((conf[novel_test]<threshold).mean()),
                       "known_rejection_rate":float((conf[known_test]<threshold).mean()),
                       "known_events":int(known_test.sum()),"unknown_events":int(novel_test.sum())}
        few={}
        draws={}
        for k in (1,5,10,20):
            all_candidates=[np.flatnonzero(val_support&(y==j)) for j in NOVEL]
            eligible=[j for j,ids in zip(NOVEL,all_candidates) if len(ids)>=k]
            candidates=[ids for ids in all_candidates if len(ids)>=k]
            picks=[]
            if eligible:
                for seed in range(10):
                    draw=np.random.default_rng(SEED+seed)
                    support=[draw.choice(ids,k,replace=False) for ids in candidates]
                    picks.append([ids.tolist() for ids in support])
                trials=[]
                for support in picks:
                    novel=normalize(np.stack([z[ids].mean(0) for ids in support]))
                    query=np.concatenate((proto,novel))
                    classes=np.r_[poses,eligible]
                    query_mask=test&np.isin(y,eligible)
                    pred=classes[(z[query_mask]@query.T).argmax(1)]
                    trials.append(scores(y[query_mask],pred,eligible))
                few[str(k)]={"mean_macro_F1":float(np.mean([trial["macro_F1"] for trial in trials])),
                             "mean_accuracy":float(np.mean([trial["accuracy"] for trial in trials])),
                             "eligible_classes":[POSES[j] for j in eligible],
                             "support_available_by_class":dict(zip(NOVEL_NAMES,map(len,all_candidates))),
                             "trials":trials}
            else:
                few[str(k)]={"mean_macro_F1":None,"mean_accuracy":None,
                             "support_available_by_class":dict(zip(NOVEL_NAMES,map(len,all_candidates)))}
            draws[str(k)]=picks
        support_draws[name]=draws
        result[name]={"known_prototypes":scores(y[known_test],nearest[known_test],poses),
                      "unknown_rejection":unknown_stats,"few_shot":few}
    write("few_shot_support_draws.json",support_draws)
    write("embedding_results.json",result)


if __name__=="__main__":
    main()
