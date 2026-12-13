import json
import numpy as np

from extract import OUT, save
from bench import split_scores


def main():
    for path in sorted(OUT.glob("*-curve.json")):
        note=json.loads(path.read_text(encoding="utf-8"))
        if "fixed_grid_test_sweep" in note:
            continue
        prefix=path.stem.removesuffix("-curve")
        with np.load(OUT/(prefix+"-evidence.npz")) as pack:
            ti=pack["fold"]=="test"
            y,p=pack["labels"][ti],pack["probabilities"][ti]
            f,r=pack["frame"][ti],pack["record_id"][ti]
            initial=pack["limits"]
        clips=np.clip(initial,.000001,.999999)
        logit=np.log(clips/(1-clips))
        out=[]
        for row in note["validation_sweep"]:
            shift=row["offset"]
            threshold=np.ones(len(initial))*1.01 if shift is None else np.where(initial>1,1.01,1/(1+np.exp(-logit-shift)))
            out.append({"offset":shift,**split_scores(y,p,threshold,f,r)})
        note["fixed_grid_test_sweep"]=out
        note["interpretation"]="All thresholds were fixed before measuring test sweeps. Matched validation budgets identify operating points without optimizing their realized test false-event rate."
        save(path.name,note)


if __name__=="__main__":
    main()
