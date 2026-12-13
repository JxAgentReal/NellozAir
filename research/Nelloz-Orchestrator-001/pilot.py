import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = Path(__file__).resolve().parents[2] / "work" / "NellozAir-FastPath"
sys.path[:0] = [str(BASE), str(BASE / "training")]
from benchmark_meta_pose import CHECKSUM, FINGER_BIN, roster
from emg2pose_data import read_bdf, targets
from gesture_replay_metrics import HOLD_FRAMES, count_events, intervals
from nelloz.hand_pose import POSES
from train_hand_generalized import macro_ap, results, thresholds_for
from train_hand_pose import pose_labels
from train_meta_gesture_head import validation_roster

OUT = Path(__file__).resolve().parent
JOB = BASE / ".fastpath/emg2pose-full"
TEACHER = BASE / ".fastpath/emg2pose-teacher"
CTX = 7
EPOCHS = 12
SEED = 733
STATIC = tuple(range(7))
DYNAMIC = tuple(range(7, 13))


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def label_audit():
    with (JOB / "metadata.csv").open(newline="", encoding="utf-8-sig") as file:
        meta = list(csv.DictReader(file))
    with (JOB / "participants.tsv").open(newline="", encoding="utf-8") as file:
        users = {r["original_user"]: r["participant_id"] for r in csv.DictReader(file, delimiter="\t")}
    sets = {fold: {users[r["user"]] for r in meta if r["split"] == fold}
            for fold in ("train", "val", "test")}
    test, val = roster(JOB), validation_roster(JOB)
    historical = json.loads((TEACHER / "paired-causal-heads.json").read_text(encoding="utf-8"))
    selected = []
    counts = defaultdict(Counter)
    distributions = {s: np.zeros((3, len(POSES)), dtype=np.int64) for s in ("train", "validation", "test")}
    overlap = np.zeros((len(POSES), len(POSES)), dtype=np.int64)
    duplicate_hashes = defaultdict(list)
    by_pose_runs = {p: [] for p in POSES}
    pairs = [(0, 4), (1, 5)]
    pair_timing = {f"{POSES[a]}/{POSES[b]}": Counter() for a, b in pairs}
    cache = TEACHER / ("causal-windows-" + CHECKSUM[:12])
    files = sorted(cache.glob("*.npz"), key=lambda p: hashlib.sha256(p.name.encode()).hexdigest())
    for path in files:
        stage, person = path.stem.split("--")
        role = "test" if person in test else "validation" if person in val else "train"
        with np.load(path, allow_pickle=False) as pack:
            frames = pack["frame"] // FINGER_BIN
            labels = pack["truth"].astype(bool)
        if not len(frames):
            continue
        labels_i = labels.astype(np.int64)
        overlap += labels_i.T @ labels_i
        distributions[role][0] += labels_i.sum(0)
        for i in range(len(POSES)):
            runs = intervals(labels[:, i], frames, 1)
            distributions[role][1, i] += len(runs)
            distributions[role][2, i] += len(intervals(labels[:, i], frames, HOLD_FRAMES[i]))
            by_pose_runs[POSES[i]].extend((runs[:, 1] - runs[:, 0] + 1).tolist())
        for a,b in pairs:
            for left,right in ((a,b),(b,a)):
                starts = intervals(labels[:, left], frames, 1)[:, 0]
                matching = intervals(labels[:, right], frames, 1)[:, 0]
                key = f"{POSES[left]}_near_{POSES[right]}"
                target = pair_timing[f"{POSES[a]}/{POSES[b]}"]
                target[f"{key}_events"] += len(starts)
                target[f"{key}_within_128ms"] += int(np.any(np.abs(starts[:, None] - matching) <= 2, axis=1).sum())
        if counts[role][stage] < 4 and len(frames) >= 70 and labels.any():
            counts[role][stage] += 1
            selected.append((role, str(path), stage, person))
    # Hash all selected raw inputs to check source duplication as well as fold separation.
    for role, path, _, _ in selected:
        raw = BASE / ".fastpath/emg2pose-bdf" / (Path(path).stem + ".bdf")
        duplicate_hashes[sha(raw)].append((role, raw.name))
    duplicates = [v for v in duplicate_hashes.values() if len(v) > 1]
    distinct = {role: {p for r, _, _, p in selected if r == role} for role in counts}
    assert not any(distinct[a] & distinct[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")))
    assert not any(len({r for r, _ in rows}) > 1 for rows in duplicates)
    assert not (sets["train"] & distinct["test"])
    write("split_manifest.json", {"records": selected, "seed": SEED, "stages": counts,
                                 "people_by_fold": {k: sorted(v) for k, v in distinct.items()}})
    audit = {"sources": ["https://github.com/facebookresearch/emg2pose", "https://nemar.org/dataset/nm000281"],
             "subjects": {"official_unique": len(users), "pilot_by_fold": {k: len(v) for k,v in distinct.items()}},
             "sessions": {"upstream_metadata_rows": len(meta), "official_unique_sessions": len({r["session"] for r in meta}),
                          "cross_subject_split_session_overlap": {f"{a}/{b}": len(
                              {r["session"] for r in meta if users[r["user"]] in distinct[a]} &
                              {r["session"] for r in meta if users[r["user"]] in distinct[b]})
                              for a,b in (("train","validation"),("train","test"),("validation","test"))}},
             "duplicates": {"official_repeated_filename": len(meta)-len({r["filename"] for r in meta}),
                            "pilot_raw_sha256_groups": duplicates, "pilot_raw_files_hashed": len(selected),
                            "near_duplicate_signal_search": None},
             "pretraining_overlap": {"meta_test_subjects_in_official_training": len(sets["train"] & distinct["test"]),
                                     "pilot_test_subjects_in_historical_test": len(distinct["test"] & set(historical["subject_ap"])),
                                     "tinymyo_subject_identity_crosswalk": None},
             "class_distribution": {role: {pose: {"positive_frames": int(a[0,i]), "runs": int(a[1,i]),
                                                  "events_after_hold": int(a[2,i])}
                                            for i,pose in enumerate(POSES)} for role,a in distributions.items()},
             "label_overlap_matrix": overlap.tolist(), "overlap_order": list(POSES),
             "pair_overlap": {f"{POSES[a]}/{POSES[b]}": {"intersection": int(overlap[a,b]),
                              "union": int(overlap[a,a]+overlap[b,b]-overlap[a,b]),
                              "timing": pair_timing[f"{POSES[a]}/{POSES[b]}"]} for a,b in pairs},
             "annotation_quality": {"sources": ["motion capture joint pose", "recording stage metadata"],
                                    "independent_gesture_event_labels": 0,
                                    "snap_tap": "Thresholded isolated finger motion + stage filter. Contact, snap sound and command intent were not measured.",
                                    "median_proxy_run_ms": {k: float(np.median(v)*64) if v else None for k,v in by_pose_runs.items()}},
             "leakage": ["Pilot uses historically inspected subjects/recordings, not a pristine final holdout.",
                         "A and deterministic oracle use input-derived targets.",
                         "Metadata session keys may identify one continuous acquisition across stages."]}
    write("dataset_audit.json", audit)
    return selected


def make_data(manifest):
    records = []
    for role, name, stage, person in manifest:
        path = Path(name)
        with np.load(path, allow_pickle=False) as pack:
            at = pack["frame"]
            y = pack["truth"]
            b1 = pack["angles"]
            heuristic = pack["heuristic"]
        emg, truth = read_bdf(BASE / ".fastpath/emg2pose-bdf" / (path.stem + ".bdf"))
        start = at[:,None] - np.arange(CTX - 1,-1,-1)[None,:]*FINGER_BIN
        index = start[:,:,None] + np.arange(FINGER_BIN)
        actual = np.median(truth[index],axis=2).astype(np.float32)
        oracle = np.zeros_like(y)
        for i in range(len(actual)):
            oracle[i] = pose_labels(targets(actual[i]),stage)[-1]
        records.append(dict(role=role, file=path.stem, person=person, stage=stage, frame=at//FINGER_BIN,
                            targets=y.astype(bool), A=actual, B1=b1.astype(np.float32),
                            kinematic_predicted=heuristic, kinematic_oracle=oracle))
        if len(records)%20 == 0:
            print("Extracted", len(records), "recordings", flush=True)
    return records


class CausalHead(nn.Module):
    def __init__(self, width=20):
        super().__init__()
        self.conv = nn.Conv1d(2 * width, 40, 3)
        self.context = nn.Conv1d(40, 40, 3, dilation=2)
        self.head = nn.Linear(40, len(POSES))

    def forward(self, sequence):
        diff = torch.diff(sequence, dim=1, prepend=sequence[:,:1])
        x = torch.cat((sequence, diff), dim=-1).transpose(1,2)
        x = F.gelu(self.conv(x))
        z = F.gelu(self.context(x)[:,:,0])
        return self.head(z), z


def output(model,x):
    with torch.inference_mode():
        parts = [model(part) for part in torch.from_numpy(x).split(1024)]
        return tuple(torch.cat([p[i] for p in parts]).numpy() for i in (0,1))


def metric(y,p,limits,frame,rec):
    score = results(p,y,limits)
    count = np.zeros((len(POSES),3), dtype=int)
    delays = []
    events = []
    for r in np.unique(rec):
        keep = rec==r
        frames = frame[keep]
        for j,hold in enumerate(HOLD_FRAMES):
            a = intervals(p[keep,j]>=limits[j],frames,hold)
            b = intervals(y[keep,j],frames,hold)
            evt = count_events(a[:,0],b,2)
            count[j] += evt[:3]
            delays.extend(evt[3])
            events.extend((int(r),POSES[j],"prediction",int(i)*64,int(k)*64) for i,k in a)
            events.extend((int(r),POSES[j],"target",int(i)*64,int(k)*64) for i,k in b)
    def summary(indices):
        a,b,c = map(int,count[list(indices)].sum(0))
        return {"TP":a,"FP":b,"FN":c,"precision":a/max(1,a+b),"recall":a/max(1,a+c),
                "F1":2*a/max(1,2*a+b+c)}
    info = summary(range(len(POSES)))
    info.update(mAP=macro_ap(score),false_activations_per_hour=float(info["FP"]*3600/(len(y)*.064)),
                latency_p50_ms=float(np.percentile(delays,50)*64) if delays else None,
                latency_p95_ms=float(np.percentile(delays,95)*64) if delays else None)
    for i,pose in enumerate(POSES):
        score[pose].update(summary([i]))
    return info,score,events,{"static":summary(STATIC),"dynamic":summary(DYNAMIC)}


def run(records, arms=("A","B1","kinematic_oracle","kinematic_predicted"),
        width=20, destination="experiments.json"):
    folds = np.concatenate([np.repeat(r["role"],len(r["frame"])) for r in records])
    frame = np.concatenate([r["frame"] for r in records])
    rec = np.repeat(np.arange(len(records)),[len(r["frame"]) for r in records])
    y = np.concatenate([r["targets"] for r in records])
    test, val, train = (folds==key for key in ("test","validation","train"))
    ans=[]
    for arm in arms:
        start=perf_counter()
        x=np.concatenate([r[arm] for r in records])
        if x.ndim==3:
            torch.manual_seed(SEED)
            model=CausalHead(width)
            mean=x[train].mean(axis=(0,1))
            sd=x[train].std(axis=(0,1)).clip(min=.001)
            x=(x-mean)/sd
            x=np.pad(x, ((0,0),(0,0),(0,width-x.shape[-1])))
            xt=torch.from_numpy(x[train])
            yt=torch.from_numpy(y[train]).float()
            weight=(len(yt)/yt.sum(0).clamp(min=1)).pow(.40).clamp(1,18)
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            best=None
            for epoch in range(EPOCHS):
                for ids in torch.randperm(len(xt)).split(1024):
                    opt.zero_grad()
                    logits,_=model(xt[ids])
                    F.binary_cross_entropy_with_logits(logits,yt[ids],pos_weight=weight).backward()
                    opt.step()
                pred=1/(1+np.exp(-output(model,x[val])[0].clip(-40,40)))
                cut,_=thresholds_for(pred,y[val])
                m=macro_ap(results(pred,y[val],cut))
                if best is None or m>best[0]:
                    best=(m,epoch+1,cut,{k:v.detach().clone() for k,v in model.state_dict().items()})
            model.load_state_dict(best[3])
            logits,embedding=output(model,x)
            p=1/(1+np.exp(-logits.clip(-40,40)))
            limits=np.array(best[2])
            stem=arm if destination=="experiments.json" else Path(destination).stem+"-"+arm
            ck=OUT/(stem+"-head.pt")
            torch.save(dict(model=best[3],mean=torch.from_numpy(mean),sd=torch.from_numpy(sd),limits=best[2]),ck)
            config={"budget_epochs":EPOCHS,"selected_epoch":best[1],"seed":SEED,"batch_size":1024,"learning_rate":.001}
            size=sum(k.numel() for k in model.parameters())
        else:
            p=x.astype(np.float32)
            limits=np.full(len(POSES),.5)
            embedding=None
            ck=None
            config={}
            size=0
        info,score,events,groups=metric(y[test],p[test],limits,frame[test],rec[test])
        per_subject={}
        for pid in sorted({r["person"] for r in records if r["role"]=="test"}):
            mask=test & np.isin(rec,[i for i,r in enumerate(records) if r["person"]==pid])
            if y[mask].any():
                per_subject[pid]=macro_ap(results(p[mask],y[mask],limits))
        stem=arm if destination=="experiments.json" else Path(destination).stem+"-"+arm
        np.savez_compressed(OUT/(stem+"-predictions.npz"),probabilities=p,labels=y,record_id=rec,frames=frame,
                            embedding=embedding if embedding is not None else np.empty((0,0)),fold=folds,thresholds=limits)
        with (OUT/(stem+"-events.csv")).open("w",newline="",encoding="utf-8") as stream:
            writer=csv.writer(stream)
            writer.writerow(("record_id","gesture","source","start_ms","end_ms"))
            writer.writerows(events)
        ans.append({"id":arm,"architecture":"matched causal TCN" if size else "deterministic kinematic rules",
                    "parameter_count":size,
                    "input_representation":{"A":"20 motion-capture angles + derivatives","B1":"20 prefix-only vemg2pose angles + derivatives",
                                            "B2":"20 offline NeuroPose angles + derivatives",
                                            "C1":"TinyMyo pooled encoder features + derivatives",
                                            "C2":"vemg2pose angles + TinyMyo pooled encoder features + derivatives",
                                            "C3":"vemg2pose angles + aligned frozen TDS encoder features + derivatives",
                                            "kinematic_oracle":"motion capture + recording stage","kinematic_predicted":"vemg2pose angles + recording stage"}[arm],
                    "training_configuration":config,"evaluation_protocol":{"split":"historical official subject holdout","test_windows":int(test.sum()),
                        "event_matching_tolerance_ms":128,"static_dynamic":groups},
                    "metrics":info,"per_class":score,"per_subject":per_subject,"confusion_matrix":[],
                    "pose_error_per_joint":{},"confidence_intervals":{},
                    "runtime":{"wall_seconds":perf_counter()-start},"checkpoint_path":str(ck) if ck else "",
                    "limitations":["Gesture labels are kinematic proxies.", "Timing is signed proxy onset offset, not hardware latency."]+
                                  (["NeuroPose uses symmetric convolutions and full 4.8-second chunks with future context."] if arm=="B2" else [])+
                                  (["Circular oracle: labels were constructed from input angles."] if "oracle" in arm or arm=="A" else [])})
        print(arm,info,flush=True)
        write(destination,ans)


if __name__=="__main__":
    torch.set_num_threads(4)
    selection=label_audit()
    run(make_data(selection))
