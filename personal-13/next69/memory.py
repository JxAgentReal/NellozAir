"""Only past and current blocks; inputs are aligned to the same 125 ms decision."""
import numpy as np
def spatial(z,mode):
    if mode=='long':return z[0]
    x=z[1]
    if mode=='short':return x
    # Short representation has 36 log-covariances followed by window mean, std, change.
    # Avoid covariance and across-channel terms in channel ablations.
    keep=[j for j in range(8) if j not in {'minus4':(3,), 'minus45':(3,4)}.get(mode,())]
    a=x[:,36:].reshape(-1,3,7,8)[:,:,:6,keep]
    f=a[:,0]
    f=np.c_[f.reshape(len(x),-1),(f-f.mean(2,keepdims=True)).reshape(len(x),-1)]
    # Causal left padding at the first long decision of every stream.
    h=np.pad(f,((8,0),(0,0)),mode='edge')
    b=h[4:-4];c=h[:-8]
    tail=x[:,:36] if mode=='all' else np.empty((len(x),0))
    return np.c_[f,b,c,f-b,b-c,a[:,1:,5,:].reshape(len(x),-1),tail]
def assemble(features,layout):
    return np.vstack([spatial(x,layout) for x in features])
def normalized(p,scale=1.0):
    a=p**scale
    return a/a.sum(axis=1,keepdims=True)
