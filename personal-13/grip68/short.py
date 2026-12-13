"""Causal 500 ms windows (1024 samples at 2048 Hz = 500 ms)."""
import numpy as np
def short(raw):
    x=np.asarray(raw).reshape(-1,256,8).astype(float)
    d=np.diff(x,axis=1)
    cap=np.maximum(np.median(abs(d),axis=1,keepdims=True)*6,6)
    d=np.clip(d,-cap,cap)
    z=np.cumsum(d,axis=1)
    z-=np.linspace(0,1,255)[None,:,None]*(z[:, -1:]-z[:,:1])
    z-=z.mean(1,keepdims=True)
    spec=abs(np.fft.rfft(z*np.hanning(255)[None,:,None],n=256,axis=1))**2/256
    energy=np.stack([np.log1p(spec[:,a:b].mean(1)) for a,b in [(3,9),(9,18),(18,34),(34,64),(64,121)]],1)
    env=np.log1p(abs(d).mean(1))
    f=np.c_[energy.reshape(len(x),-1),env,env-env.mean(1,keepdims=True)]
    u=np.lib.stride_tricks.sliding_window_view(f,4,axis=0)
    cov=d.transpose(0,2,1)@d/255
    a=np.lib.stride_tricks.sliding_window_view(cov,4,axis=0).mean(-1)
    s,v=np.linalg.eigh(a+np.eye(8))
    cm=((v*np.log(np.maximum(s,1))[:,None,:])@v.transpose(0,2,1))[:,*np.triu_indices(8)]
    return np.c_[cm,u.mean(2),u.std(2),u[:,:,2:].mean(2)-u[:,:,:2].mean(2)]
