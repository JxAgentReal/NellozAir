"""Causal spatial contrasts and local onset features. Requires only EMG summaries."""
import numpy as np
def motion_features(l,s):
    x=l[:,248:392].reshape(-1,24,6)
    signal=x[:,:8]
    d=signal-signal[:,:,:2].mean(2,keepdims=True)
    env=signal.mean(1)
    spatial=signal-env[:,None,:]
    energy=s[:,36:92].reshape(-1,7,8)
    relative=energy-energy.mean(2,keepdims=True)
    return np.c_[l[:,:120],l[:,248:392],s[:,:92],
              d.reshape(len(l),-1),spatial.reshape(len(l),-1),
              np.diff(env,axis=1),relative.reshape(len(l),-1),
              np.ptp(signal,axis=2),np.diff(signal,axis=2).std(2)]
