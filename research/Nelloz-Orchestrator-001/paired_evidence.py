import csv
import json

import numpy as np

from evaluate import pooled_ap, load
from pilot import OUT, POSES, SEED, write


def paired(run,source,other,people):
    with np.load(OUT/f"{run}-{source}-predictions.npz") as a, np.load(OUT/f"{run}-{other}-predictions.npz") as b:
        mask=a["fold"]=="test"
        assert np.array_equal(a["record_id"],b["record_id"])
        assert np.array_equal(a["frames"],b["frames"])
        assert np.array_equal(a["labels"],b["labels"])
        ids=a["record_id"][mask]
        subjects=np.array([people[i] for i in ids])
        pa,pb=a["probabilities"][mask],b["probabilities"][mask]
        labels=a["labels"][mask]
    parts=[np.flatnonzero(subjects==p) for p in np.unique(subjects)]
    rng=np.random.default_rng(SEED)
    classes=range(len(POSES))
    samples=[]
    for i in range(150):
        js=np.concatenate([parts[j] for j in rng.integers(len(parts),size=len(parts))])
        samples.append(pooled_ap(labels[js],pb[js],classes)-pooled_ap(labels[js],pa[js],classes))
    return {"mAP_delta":pooled_ap(labels,pb,classes)-pooled_ap(labels,pa,classes),
            "paired_subject_95pct":np.percentile(samples,[2.5,97.5]).tolist(),
            "resamples":len(samples)}


def main():
    pose_people=[r[3] for r in load("split_manifest.json")["records"]]
    tiny_people=[r["person"] for r in load("tiny-split-manifest.json")]
    comparisons={}
    for run,arms,people in (("matched-pose",("A","B2","C3"),pose_people),
                            ("matched-tiny",("C1","C2"),tiny_people)):
        for arm in arms:
            comparisons[f"{run}:{arm}-B1"]=paired(run,"B1",arm,people)
    write("paired-representation-evidence.json",comparisons)


if __name__=="__main__":
    main()
