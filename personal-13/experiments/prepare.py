import sys
sys.path.insert(0,'..')
import train as b
from train import np,joblib
base=b.features
def both(x):
    a=base(x)
    z=x.reshape(-1,256,8).astype(float)
    z-=np.median(z,axis=1,keepdims=True)
    # Winsorize transient electrode spikes within each completed block.
    cap=np.maximum(4,5*np.median(abs(z),axis=1,keepdims=True))
    z=np.clip(z,-cap,cap)
    r=base(z.reshape(-1,8))
    s=np.log1p(np.mean(abs(z),axis=1))
    v=np.log1p(np.mean(abs(np.diff(z,axis=1)),axis=1))
    f=np.c_[s,s-s.mean(1,keepdims=True),v-s]
    w=np.lib.stride_tricks.sliding_window_view(f,12,axis=0)
    seq=w.reshape(len(w),24,6,2).mean(3)
    temporal=np.c_[seq.reshape(len(w),-1),np.diff(seq,axis=2).reshape(len(w),-1),w.argmax(2)]
    assert a.shape[1]==248
    return np.c_[a,r,temporal]
b.features=both
data=b.prepare()
joblib.dump(data,'features.joblib')
print(len(data),sum(len(d[2]) for d in data))
