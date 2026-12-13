from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from extract import OUT, TEACHER
from bench import Dataset, emit
from compare_meta_gesture_heads import load_head


def main():
    torch.set_num_threads(2)
    data=Dataset(False)
    ck=TEACHER/"causal-gesture-head.npz"
    model,limits=load_head(ck)
    parameters=sum(t.numel() for t in model.parameters())
    for arm,feature in (("R0_I0","native"),("R0_I1","retained")):
        start=perf_counter()
        arrays=[]
        for _,name,_,_ in data.files:
            with np.load(OUT/"native_features"/Path(name).name) as pack:
                arrays.append(pack[feature])
        x=torch.from_numpy(np.concatenate(arrays))
        with torch.inference_mode():
            p=torch.cat([model(piece).sigmoid() for piece in x.split(4096)]).numpy()
        emit(data,arm,p,limits,parameters,ck,perf_counter()-start,
             {"threshold_source":"Unchanged historical thresholds",
              "input":feature,"purpose":"Input-only swap into the exact historical head. It was trained on I2."})


if __name__=="__main__":
    main()
