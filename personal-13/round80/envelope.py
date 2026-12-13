"""Half-second EMG envelopes. No assumed channel order or absolute amplitude across devices."""
import numpy as np
def invariant(rms):
    z=np.log(np.maximum(1e-12,rms+.015*rms.mean((1,2),keepdims=True)))
    z-=z.mean((1,2),keepdims=True)
    time=z.mean(2)
    ch=z.mean(1)
    centered=z-ch[:,None,:]
    diff=np.diff(centered,axis=1)
    return np.c_[time,z.std(2),z.max(2),centered.max(2),centered.min(2),
        np.abs(diff).mean(2),np.abs(diff).max(2),np.diff(time,axis=1),
        ch.std(1),ch.max(1),ch.min(1),np.quantile(ch,[.25,.75],axis=1).T,
        time.std(1),time.max(1),time.min(1),centered.std(1).mean(1),centered.std(1).max(1),
        np.abs(diff).mean((1,2)),np.abs(diff).max((1,2))]
def personal(raw):
    a=raw.reshape(-1,128,8).astype(float)
    rms=a.std(1)
    w=np.lib.stride_tricks.sliding_window_view(rms,8,axis=0)[::2].transpose(0,2,1)
    return invariant(w)
def external(raw):
    # N x samples x channels. Eight subwindows account for noninteger sample boundaries.
    return invariant(np.stack([v.std(1) for v in np.array_split(raw,8,axis=1)],1))
