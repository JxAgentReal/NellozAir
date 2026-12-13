from collections import Counter, defaultdict
import hashlib
import tarfile
from io import BytesIO

import torch
from safetensors.torch import load_file

from pilot import OUT, TEACHER, sha, write


def fingerprints(state):
    return Counter((str(t.dtype),tuple(t.shape),hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest())
                   for t in state.values() if isinstance(t,torch.Tensor))


class IgnoredConfiguration:
    def __init__(self,*args,**kwargs):
        pass

    def __setstate__(self,state):
        pass


def load_weights(data):
    buffer=BytesIO(data)
    names=torch.serialization.get_unsafe_globals_in_checkpoint(buffer)
    substitutes=[(IgnoredConfiguration,k) for k in names if k.startswith(("omegaconf.","typing."))]
    buffer.seek(0)
    with torch.serialization.safe_globals(substitutes + [dict,list,tuple,str,int,float,bool,set,defaultdict]):
        return torch.load(buffer,map_location="cpu",weights_only=True)


def main():
    official=OUT/"meta-official-checkpoints.tar.gz"
    outputs=[]
    with tarfile.open(official,"r:gz") as archive:
        for member in archive:
            name=member.name.rsplit("/",1)[-1]
            if name not in ("regression_vemg2pose.ckpt","regression_neuropose.ckpt") or not member.isfile():
                continue
            with archive.extractfile(member) as f:
                data=f.read()
            cached=TEACHER/"model.safetensors" if name=="regression_vemg2pose.ckpt" else OUT/"NeuroPose-emg2pose.safetensors"
            row={"official_archive_member":member.name,"official_sha256":hashlib.sha256(data).hexdigest(),
                 "safetensors_sha256":sha(cached),"official_source":"https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_model_checkpoints.tar.gz"}
            try:
                converted=fingerprints(load_file(cached))
                model=load_weights(data)
                released=fingerprints(model["state_dict"])
                row.update(official_tensor_count=sum(released.values()),safetensors_tensor_count=sum(converted.values()),
                           byte_identical_tensors=sum((released&converted).values()),
                           all_converted_tensors_match=not bool(converted-released))
            except Exception as error:
                row["verification_error"]=str(error)
            outputs.append(row)
    write("meta-official-verification.json",outputs)


if __name__=="__main__":
    main()
