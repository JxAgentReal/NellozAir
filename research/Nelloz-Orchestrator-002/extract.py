import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

OUT=Path(__file__).resolve().parent
OLD=OUT.with_name("Nelloz-Orchestrator-001")
sys.path.insert(0,str(OLD))
from pilot import BASE, TEACHER, read_bdf, FINGER_BIN, CTX, sha
from benchmark_meta_pose import WINDOW, PackedLstm, decode_causal, load_reference


def save(name,value):
    dest=OUT/name
    temp=dest.with_suffix(".tmp")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(dest)


def manifest():
    return json.loads((OLD/"split_manifest.json").read_text())["records"]


def origins(n,context):
    width=min(n,WINDOW)
    stride=((WINDOW-context)//FINGER_BIN-CTX+1)*FINGER_BIN
    offsets=list(range(0,n-width+1,stride))
    if n-width-offsets[-1]>=FINGER_BIN:
        offsets.append(n-width)
    return width,offsets


@torch.inference_mode()
def decode_record(model,stepper,raw,at):
    context=model.left_context
    width,offsets=origins(len(raw),context)
    starts=at[:,None]-np.arange(CTX-1,-1,-1)*128
    p0=np.full((len(at),CTX,20),np.nan,dtype=np.float32)
    p1=np.full_like(p0,np.nan)
    z=np.full((len(at),CTX,64),np.nan,dtype=np.float32)
    last=0
    usable=[]
    extent=(width-context)//128*128
    for offset in offsets:
        begin=offset+context
        sel=(at>=max(last,begin+(CTX-1)*128))&(at<begin+extent)
        last=begin+extent
        if sel.any():
            usable.append((offset,sel))
    for group in range(0,len(usable),12):
        desc=usable[group:group+12]
        native=np.stack([raw[i:i+width] for i,_ in desc])
        retained=native.copy()
        retained[:,:,1::2]=0
        sig=np.concatenate((native,retained))
        pose=decode_causal(model,sig,stepper=stepper)
        emg=torch.from_numpy(np.ascontiguousarray(native.transpose(0,2,1)))
        features=model.network(emg).transpose(1,2).numpy()
        for i,(offset,sel) in enumerate(desc):
            local=starts[sel]-offset-context
            indices=local[:,:,None]+np.arange(128)
            p0[sel]=np.median(pose[i,indices],axis=2)
            p1[sel]=np.median(pose[i+len(desc),indices],axis=2)
            z[sel]=features[i,(local+127)//80]
    assert np.isfinite(p0).all() and np.isfinite(p1).all() and np.isfinite(z).all()
    return p0,p1,z


def main():
    torch.set_num_threads(5)
    model=load_reference(TEACHER)
    with torch.inference_mode():
        stepper=PackedLstm(model.decoder)
    out=OUT/"native_features"
    out.mkdir(exist_ok=True)
    start=perf_counter()
    for i,(_,filename,stage,subject) in enumerate(manifest()):
        file=Path(filename)
        dest=out/(file.stem+".npz")
        if dest.exists():
            continue
        with np.load(file) as p:
            at,y,interp = p["frame"],p["truth"],p["angles"].astype(np.float32)
        raw,truth=read_bdf(BASE/".fastpath/emg2pose-bdf"/(file.stem+".bdf"))
        start_bins=at[:,None]-np.arange(CTX-1,-1,-1)*128
        actual=np.median(np.nan_to_num(truth[start_bins[:,:,None]+np.arange(128)]),axis=2)
        native,retained,latent=decode_record(model,stepper,raw,at)
        temp=dest.with_suffix(".part")
        with temp.open("wb") as stream:
            np.savez(stream,native=native,retained=retained,latent=latent,
                     interp=interp,actual=actual,labels=y,at=at)
        temp.replace(dest)
        if (i+1)%5==0:
            print(i+1,perf_counter()-start,flush=True)
    save("extraction.json",{"model_sha256":sha(TEACHER/"model.safetensors"),"records":len(manifest()),
                            "wall_seconds_current_invocation":perf_counter()-start})


if __name__=="__main__":
    main()
