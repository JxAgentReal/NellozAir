import numpy as np
import torch
from pathlib import Path

from extract import BASE, TEACHER, manifest, read_bdf, decode_record, save, load_reference, PackedLstm
from benchmark_meta_pose import interpolated_electrodes


def main():
    torch.set_num_threads(2)
    m=load_reference(TEACHER)
    with torch.inference_mode():
        stepper=PackedLstm(m.decoder)
    samples=[]
    for role in ("train","validation","test"):
        row=next(r for r in manifest() if r[0]==role)
        path=Path(row[1])
        with np.load(path) as old:
            at=old["frame"]
            original=old["angles"]
        emg,_=read_bdf(BASE/".fastpath/emg2pose-bdf"/(path.stem+".bdf"))
        p,_,_=decode_record(m,stepper,interpolated_electrodes(emg),at)
        error=np.abs(p-original.astype(np.float32))
        samples.append({"role":role,"record":path.stem,"windows":len(at),
                        "same_after_float16_fraction":float((p.astype(np.float16)==original).mean()),
                        "max_abs_error_rad":float(error.max()),"MAE_rad":float(error.mean())})
    save("interpolation-cache-verification.json",samples)


if __name__=="__main__":
    main()
