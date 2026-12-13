import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
from types import ModuleType

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file

from pilot import BASE, CTX, OUT, TEACHER, make_data, run, sha, write, FINGER_BIN, read_bdf
from benchmark_meta_pose import WINDOW, interpolated_electrodes, load_reference


def verify(name, manifest, remote_name="model.safetensors"):
    source = json.loads((OUT/manifest).read_text(encoding="utf-8-sig"))
    expected = next(row["lfs"]["sha256"] for row in source["siblings"]
                    if row["rfilename"] == remote_name)
    path = OUT/name
    assert sha(path) == expected
    return load_file(path), source["sha"], expected


def neuro_model():
    # Standalone execution of the upstream architecture. Metadata, initializer,
    # and batch-size training shim are unused once all weights load in eval mode.
    sys.path.insert(0,str(OUT/"deps"))
    class Metadata:
        def __init__(self, **kw):
            super().__init__()
            self.__dict__.update(kw)
    source=(OUT/"neuropose_reference.py").read_text(encoding="utf-8")
    source="\n".join(line for line in source.splitlines() if not line.startswith("from braindecode."))
    ns={"EEGModuleMixin":Metadata,"init_weights_":lambda *a,**k:None,
        "_disable_batch_norm_training_if_batch_size_one":lambda fn:fn}
    exec(compile(source,"neuropose_reference.py","exec"),ns)
    cfg=json.loads((OUT/"NeuroPose-emg2pose-config.json").read_text())
    del cfg["activation"],cfg["braindecode_version"]
    model=ns["NeuroPose"](**cfg).eval()
    weights,revision,digest=verify("NeuroPose-emg2pose.safetensors","braindecode-NeuroPose-emg2pose.json")
    model.load_state_dict(weights,strict=True)
    return model, {"sha256":digest,"revision":revision,"parameters":sum(p.numel() for p in model.parameters())}


@torch.inference_mode()
def neuro_features(model, emg, starts):
    chunks=[]
    step=9600
    for offset in range(0,len(emg),step):
        x=emg[offset:offset+step]
        if len(x)<step:
            x=np.pad(x,((0,step-len(x)),(0,0)),mode="edge")
        x=torch.from_numpy(np.ascontiguousarray(x.T[None]))
        chunks.append(model(x)[0].numpy())
    p=np.concatenate(chunks)
    return np.median(p[starts[:,:,None]+np.arange(FINGER_BIN)],axis=2).astype(np.float32)


@torch.inference_mode()
def tds_features(model, emg, at):
    context=model.left_context
    width=min(len(emg), WINDOW)
    limit=(width-context)//FINGER_BIN*FINGER_BIN
    stride=((WINDOW-context)//FINGER_BIN-CTX+1)*FINGER_BIN
    offsets=list(range(0,len(emg)-width+1,stride))
    if len(emg)-width-offsets[-1]>=FINGER_BIN:
        offsets.append(len(emg)-width)
    out=np.full((len(at),CTX,64),np.nan,dtype=np.float32)
    next_frame=0
    for offset in offsets:
        begin=offset+context
        selected=(at>=max(next_frame,begin+(CTX-1)*FINGER_BIN)) & (at<begin+limit)
        next_frame=begin+limit
        if not selected.any():
            continue
        ends=at[selected,None]-begin-np.arange(CTX-1,-1,-1)*FINGER_BIN+FINGER_BIN-1
        x=torch.from_numpy(np.ascontiguousarray(emg[offset:offset+width].T[None]))
        z=model.network(x)[0].T.numpy()
        out[selected]=z[ends//80]
    assert np.isfinite(out).all()
    return out


def get_records():
    manifest=json.loads((OUT/"split_manifest.json").read_text())["records"]
    return manifest, make_data(manifest)


def main():
    torch.set_num_threads(4)
    args=argparse.ArgumentParser()
    args.add_argument("--neuro", action="store_true")
    mode=args.parse_args()
    manifest,records=get_records()
    model=load_reference(TEACHER)
    neuro=None
    if mode.neuro:
        try:
            neuro, meta=neuro_model()
            write("neuropose-verification.json",meta)
        except Exception as error:
            write("neuropose-error.json",{"error":repr(error)})
    folder=OUT/"pose_features"
    folder.mkdir(exist_ok=True)
    timings=[]
    for (role,name,stage,person),r in zip(manifest,records,strict=True):
        dest=folder/(Path(name).stem+".npz")
        start=perf_counter()
        if not dest.is_file() or (neuro is not None and "B2" not in np.load(dest).files):
            with np.load(name) as cached:
                at=cached["frame"]
            x,_=read_bdf(BASE/".fastpath/emg2pose-bdf"/(Path(name).stem+".bdf"))
            x=interpolated_electrodes(x)
            tds=tds_features(model,x,at)
            estimates={"C3":np.concatenate((r["B1"],tds),axis=-1)}
            if neuro is not None:
                starts=at[:,None]-np.arange(CTX-1,-1,-1)*FINGER_BIN
                estimates["B2"]=neuro_features(neuro,x,starts)
            np.savez_compressed(dest,**estimates)
        with np.load(dest) as pack:
            r.update({k:pack[k] for k in pack.files})
        timings.append(perf_counter()-start)
        if len(timings)%10==0:
            print("Extracted representations:",len(timings), flush=True)
    write("pose-extraction-runtime.json",{"recordings":len(timings),"wall_seconds":sum(timings)})
    errors={arm:np.concatenate([(r[arm][:,-1]-r["A"][:,-1]) for r in records if r["role"]=="test"])
            for arm in ("B1","B2") if all(arm in r for r in records)}
    write("joint_errors.json",{arm:{"MAE_rad":np.abs(x).mean(0).tolist(),"RMSE_rad":np.sqrt((x*x).mean(0)).tolist()}
                               for arm,x in errors.items()})
    arms=tuple(arm for arm in ("A","B1","C3","B2") if all(arm in r for r in records))
    run(records,arms,84,"matched-pose.json")


if __name__=="__main__":
    main()
