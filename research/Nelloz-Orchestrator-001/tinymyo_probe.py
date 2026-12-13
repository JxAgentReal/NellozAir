import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter
from types import ModuleType

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, tf2sos
import torch
from torch import nn

from pilot import OUT, BASE, CTX, make_data, read_bdf, run, write
from benchmark_meta_pose import interpolated_electrodes
from representations import verify


class EvalMlp(nn.Module):
    """The two-Linear timm Mlp branch used by TinyMyo, with eval dropout."""
    def __init__(self,in_features,hidden_features,act_layer,drop):
        super().__init__()
        self.fc1=nn.Linear(in_features,hidden_features)
        self.act=act_layer()
        self.fc2=nn.Linear(hidden_features,in_features)

    def forward(self,x):
        return self.fc2(self.act(self.fc1(x)))


def build():
    sys.path.insert(0,str(OUT/"deps"))
    cfg=json.loads((OUT/"TinyMyo-config.json").read_text())
    del cfg["_target_"]
    assert cfg["task"]=="pretraining" and cfg["drop_path"]==0
    src=OUT/"BioFoundation/models/TinyMyo.py"
    code="\n".join(line for line in src.read_text(encoding="utf-8").splitlines()
                   if not line.startswith("from timm."))
    module=ModuleType("tinymyo_eval_reference")
    sys.modules[module.__name__]=module
    module.__dict__.update(Mlp=EvalMlp,DropPath=nn.Identity,
                           __call_trunc_normal_=torch.nn.init.trunc_normal_)
    exec(compile(code,str(src),"exec"),module.__dict__)
    weights,revision,digest=verify("TinyMyo.safetensors","PulpBio-TinyMyo.json",
                                   "pretraining/TinyMyo/TinyMyo.safetensors")
    model=module.TinyMyo(**cfg).eval()
    model.load_state_dict({k.removeprefix("model."):v for k,v in weights.items()},strict=True)
    write("tinymyo-verification.json",{"checkpoint_sha256":digest,"revision":revision,
            "parameters":sum(p.numel() for p in model.parameters()),"upstream_git":"d4484feccf62eeec666380cb55b5d5b1d517cd71",
            "forward":"Original eval architecture with equivalent eval-only timm MLP replacement."})
    model.model_head=nn.Identity()
    return model


@torch.inference_mode()
def extract(model,emg,at):
    # Forward-only filter to avoid leaking samples after the requested endpoint.
    sos=butter(4,[20,450],"bandpass",fs=2000,output="sos")
    notch=tf2sos(*iirnotch(50,30,fs=2000))
    data=sosfilt(np.concatenate((sos,notch)),emg,axis=0).astype(np.float32)
    points=at[:,None]-np.arange(CTX-1,-1,-1)*128+128
    unique,index=np.unique(points,return_inverse=True)
    vectors=[]
    for stop in np.array_split(unique,max(1,(len(unique)+7)//8)):
        clips=data[stop[:,None]+np.arange(-1000,0)]
        clips=clips-clips.min(axis=1,keepdims=True)
        clips=clips/clips.max(axis=1,keepdims=True).clip(min=1e-8)
        inp=torch.from_numpy(np.ascontiguousarray(clips.transpose(0,2,1)))
        vectors.append(model(inp).reshape(len(inp),16,50,192)[:,:,-8:,:].mean(dim=(1,2)).numpy())
    return np.concatenate(vectors)[index.reshape(points.shape)]


def main():
    torch.set_num_threads(3)
    model=build()
    manifest=json.loads((OUT/"split_manifest.json").read_text())["records"]
    subset={}
    for row in manifest:
        subset.setdefault((row[0],row[2]),row)
    subset=list(subset.values())
    records=make_data(subset)
    out=OUT/"tiny_features"
    out.mkdir(exist_ok=True)
    timings=[]
    plan=[]
    for row,r in zip(subset,records,strict=True):
        role,path,stage,person=row
        at=np.load(path)["frame"]
        left=max(0,(len(at)-64)//2)
        pick=slice(left,left+64)
        for key in ("A","B1","targets","frame","kinematic_oracle","kinematic_predicted"):
            r[key]=r[key][pick]
        plan.append({"record":Path(path).stem,"stage":stage,"role":role,"person":person,
                     "first_row":left,"last_row_exclusive":left+len(at[pick])})
        dest=out/(Path(path).stem+".npz")
        start=perf_counter()
        if not dest.is_file():
            raw,_=read_bdf(BASE/".fastpath/emg2pose-bdf"/(Path(path).stem+".bdf"))
            z=extract(model,interpolated_electrodes(raw),at[pick])
            assert np.isfinite(z).all()
            np.savez_compressed(dest,latent=z,end_samples=at[pick]+128)
        with np.load(dest) as pack:
            r["C1"]=pack["latent"]
        r["C2"]=np.concatenate((r["B1"],r["C1"]),axis=-1)
        timings.append(perf_counter()-start)
        print("TinyMyo windows:",len(timings),"/",len(records),flush=True)
    write("tiny-split-manifest.json",plan)
    write("tiny-runtime.json",{"per_record_seconds":timings,"total_seconds":sum(timings)})
    run(records,("A","B1","C1","C2"),212,"matched-tiny.json")


if __name__=="__main__":
    main()
