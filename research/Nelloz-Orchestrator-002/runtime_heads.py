from time import perf_counter_ns

import numpy as np
import torch

from extract import OUT, TEACHER, manifest, save
from bench import Model
from compare_meta_gesture_heads import load_head


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    sample_path=manifest()[0][1]
    with np.load(sample_path) as p:
        historical=torch.from_numpy(p["angles"][:1].astype(np.float32))
    legacy,_=load_head(TEACHER/"causal-gesture-head.npz")
    scenarios={"R0":(legacy,(historical,))}
    for arm in ("R1","R2","R3","R4","R5","R6","I1","I2","I3"):
        path=OUT/(arm+"-head.pt")
        if not path.exists():
            continue
        checkpoint=torch.load(path,map_location="cpu",weights_only=True)
        m=Model(arm).eval()
        m.load_state_dict(checkpoint["model"])
        scenarios[arm]=(m,(torch.zeros((1,7,84)) if m.pose else None,
                           torch.ones((1,7,128,8 if arm=="I3" else 16)) if m.raw else None))
    print("Forward-only head timing",flush=True)
    out={}
    for arm,(model,args) in scenarios.items():
        for _ in range(25):
            model(*args)
        ms=[]
        for _ in range(250):
            t=perf_counter_ns()
            model(*args)
            ms.append((perf_counter_ns()-t)/1e6)
        out[arm]={"median_ms":float(np.median(ms)),"p95_ms":float(np.percentile(ms,95)),
                  "p99_ms":float(np.percentile(ms,99)),
                  "max_ms":max(ms),"parameters":sum(x.numel() for x in model.parameters())}
    save("head-runtime.json",{"methods":out,"threads":1,"batch_size":1,"trials":250,
                              "scope":"CPU model forward on shape-compatible tensors. Excludes feature extraction, communication, and event hold."})


if __name__=="__main__":
    main()
