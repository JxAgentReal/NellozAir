import csv
import hashlib
import json
import platform
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata
import torch

from pilot import OUT, BASE, TEACHER, POSES, SEED, read_bdf, write, sha


def load(name,default=None):
    p=OUT/name
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else default


def class_ap(y,s):
    n=y.sum()
    if not n:
        return None
    order=np.argsort(-s,kind="stable")
    scores=s[order]
    truth=y[order]
    tie_end=np.r_[np.flatnonzero(np.diff(scores)),len(scores)-1]
    tp=np.cumsum(truth)[tie_end]
    return float((np.diff(tp,prepend=0)*tp/(tie_end+1)).sum()/n)


def pooled_ap(y,s,subset):
    valid=[v for i in subset if (v:=class_ap(y[:,i],s[:,i])) is not None]
    return float(np.mean(valid)) if valid else None


def bootstrap(y,s,person,iterations=150):
    rng=np.random.default_rng(SEED)
    people=np.unique(person)
    partitions=[np.flatnonzero(person==p) for p in people]
    values=[]
    for _ in range(iterations):
        i=np.concatenate([partitions[j] for j in rng.integers(len(people),size=len(people))])
        values.append(pooled_ap(y[i],s[i],range(len(POSES))))
    return np.percentile(values,[2.5,97.5]).tolist()


def confusion(stem):
    order={name:i for i,name in enumerate(POSES)}
    by_record={}
    with (OUT/(stem+"-events.csv")).open(newline="",encoding="utf-8") as file:
        for r in csv.DictReader(file):
            events=by_record.setdefault(r["record_id"],{"prediction":[],"target":[]})
            events[r["source"]].append((order[r["gesture"]],int(r["start_ms"]),int(r["end_ms"])))
    size=len(order)+1
    matrix=np.zeros((size,size),dtype=int)
    for events in by_record.values():
        truth=events["target"]
        pred=events["prediction"]
        candidates=[]
        for i,(a,start,end) in enumerate(truth):
            for j,(b,point,_) in enumerate(pred):
                if start-128<=point<=end+128:
                    candidates.append((a!=b,abs(start-point),i,j))
        chosen_i=set()
        chosen_j=set()
        for _,_,i,j in sorted(candidates):
            if i not in chosen_i and j not in chosen_j:
                matrix[truth[i][0],pred[j][0]]+=1
                chosen_i.add(i)
                chosen_j.add(j)
        for i,(a,_,__) in enumerate(truth):
            if i not in chosen_i:
                matrix[a,-1]+=1
        for j,(b,_,__) in enumerate(pred):
            if j not in chosen_j:
                matrix[-1,b]+=1
    return matrix.tolist()


def collect(file,manifest,errors):
    rows=load(file,[])
    name=Path(file).stem
    for e in rows:
        arm=e["id"]
        stem=arm if name=="experiments" else name+"-"+arm
        with np.load(OUT/(stem+"-predictions.npz")) as p:
            mask=p["fold"]=="test"
            y=p["labels"][mask]
            s=p["probabilities"][mask]
            rec=p["record_id"][mask]
        person=np.array([manifest[i] for i in rec])
        e["run"]=name
        eval_=e["evaluation_protocol"]
        eval_["test_subjects"]=int(len(np.unique(person)))
        eval_["test_proxy_hours"]=float(len(y)*.064/3600)
        eval_["mAP_method"]="Legacy frame AP, stable score-sort ties; classes without positives excluded."
        eval_["mAP_tie_grouped"]=pooled_ap(y,s,range(len(POSES)))
        eval_["confusion_matrix_order"]=list(POSES)+["background"]
        eval_["confusion_matrix_method"]="Greedy one-to-one global event pairs. Same-class pairs prioritized, then nearest onset. Background captures unmatched events. Diagnostic pairing differs from historical event matcher."
        eval_["selection"]="Stage-balanced hash-order records, at least one labeled proxy across each parent recording; evaluation includes both all-negative and positive windows within selected recordings."
        if name=="matched-tiny":
            eval_["selection"]+=" One recording per stage/fold and its middle 64 valid windows."
        eval_["static_dynamic"]["static"]["tie_grouped_mAP"]=pooled_ap(y,s,range(7))
        eval_["static_dynamic"]["dynamic"]["tie_grouped_mAP"]=pooled_ap(y,s,range(7,13))
        e["confusion_matrix"]=confusion(stem)
        e["confidence_intervals"]={"mAP_tie_grouped_subject_bootstrap_95pct":bootstrap(y,s,person)}
        e["pose_error_per_joint"]=errors.get(arm,{}) if name=="matched-pose" else {}
        e["prediction_path"]=str(OUT/(stem+"-predictions.npz"))
        e["event_path"]=str(OUT/(stem+"-events.csv"))
        if name=="matched-tiny" and arm in ("C1","C2"):
            e["limitations"].append("Published TinyMyo pretraining configuration includes official EMG2Pose test files; the checkpoint's exact recorded exposures are not public.")
    return rows


def main():
    manifest=load("split_manifest.json")["records"]
    tiny=load("tiny-split-manifest.json",[])
    errors=load("joint_errors.json",{})
    rows=collect("experiments.json",[r[3] for r in manifest],errors)
    rows+=collect("matched-pose.json",[r[3] for r in manifest],errors)
    rows+=collect("matched-tiny.json",[r["person"] for r in tiny],errors)
    write("evaluated_experiments.json",rows)
    audit=load("dataset_audit.json")
    cache=list((TEACHER/"causal-windows-95370f617756").glob("*.npz"))
    audit["sessions"]["causal_recording_caches"]=len(cache)
    audit["sessions"]["audit_scope"]="All local causal-window caches for labels; raw byte checksum for the selected pilot."
    audit["pretraining_overlap"]["tinymyo_config_includes_emg2pose_test"]=True
    audit["pretraining_overlap"]["tinymyo_exact_checkpoint_window_exposure"]=None
    audit["pretraining_overlap"]["tinymyo_config_evidence"]=[
        str(OUT/"BioFoundation/config/data_module/emg_pretrain_data_module.yaml"),
        str(OUT/"BioFoundation/data_module/pretrain_data_module.py")]
    audit["leakage"].append("TinyMyo's public default pretraining datamodule randomly splits each source independently into training and validation, including the official EMG2Pose test HDF5. Cross-encoder comparisons with TinyMyo can be optimistic.")
    audit["annotation_quality"]["verification_source"]=str(BASE/"training/train_hand_pose.py")
    audit["annotation_quality"]["scope"]="Counts describe scripted stage-filtered proxies, including ambiguous stage windows treated as negative. Neither command intent nor physical finger contact or acoustic snap onset is available."
    audit["duplicates"]["pilot_payload_sha256_groups"]=payload_duplicates(manifest)
    write("extended_dataset_audit.json",audit)
    write("environment.json",{"platform":platform.platform(),"python":platform.python_version(),
          "torch":str(torch.__version__),"numpy":np.__version__,"cuda":torch.cuda.is_available(),
          "sensor_simulation":"Even electrodes 0,2,...,14 retained at 2000 Hz; each missing odd electrode interpolated from adjacent even channels with circular wrap. No physical 8-electrode transfer validation.",
          "sample_rate_hz":2000,"frame_ms":64,"head_input_frames":7})


def payload_duplicates(manifest):
    groups={}
    sources=[]
    for role,filename,stage,person in manifest:
        name=Path(filename).stem
        path=BASE/".fastpath/emg2pose-bdf"/(name+".bdf")
        # Ignore BDF header bytes (dates, identities, padding fields).
        with path.open("rb") as f:
            header=f.read(256)
            f.seek(int(header[184:192]))
            digest=hashlib.file_digest(f,"sha256").hexdigest()
        groups.setdefault(digest,[]).append((role,name))
        sources.append({"record":name,"fold":role,"path":str(path),"payload_sha256":digest})
    write("pilot_raw_fingerprints.json",sources)
    return [entry for entry in groups.values() if len(entry)>1]


if __name__=="__main__":
    main()
