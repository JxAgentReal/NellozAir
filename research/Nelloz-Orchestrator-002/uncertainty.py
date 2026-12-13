import json
from pathlib import Path
import numpy as np

from extract import OUT, manifest, save
from pilot import POSES
from evaluate import pooled_ap


def main():
    arms=("R0","R1","R2","R3","R4","R5","R6","I1","I2","I3")
    subjects=np.array([r[3] for r in manifest()])
    valid=[a for a in arms if (OUT/f"{a}-evidence.npz").exists()]
    if "R3" not in valid:
        return
    with np.load(OUT/"R3-evidence.npz") as pack:
        test=pack["fold"]=="test"
        y=pack["labels"][test]
        ids=pack["record_id"]
        samples=pack["anchor_sample"]
    people=subjects[ids[test]]
    rng=np.random.default_rng(2027)
    parts=[np.flatnonzero(people==p) for p in np.unique(people)]
    draws=[np.concatenate([parts[i] for i in rng.integers(len(parts),size=len(parts))]) for _ in range(100)]
    seen={}
    keys=set()
    for arm in valid:
        with np.load(OUT/f"{arm}-evidence.npz") as pack:
            assert np.array_equal(pack["record_id"],ids)
            assert np.array_equal(pack["anchor_sample"],samples)
            assert np.array_equal(pack["labels"][test],y)
            pred=pack["probabilities"][test]
        seen[arm]=np.array([pooled_ap(y[j],pred[j],range(len(POSES))) for j in draws])
    out={}
    for a,b in (("R3","I1"),("R3","I2"),("R3","I3"),("R3","R4"),("R3","R5"),
                ("R0","R1"),("R0","R2"),("R0","R3"),("R0","R6"),("R1","R2")):
        if a in seen and b in seen:
            delta=seen[b]-seen[a]
            out[b+"-"+a]=np.percentile(delta,[2.5,97.5]).tolist()
    save("paired-uncertainty.json",{"mAP_delta_95pct_intervals":out,"method":"Paired bootstrap over test subjects",
                                  "draws":len(draws),"test_subjects":len(parts)})


if __name__=="__main__":
    main()
