import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
def spectral(raw):
    x=raw.astype(float).reshape(-1,256,8)
    d=np.diff(x,axis=1)
    cap=np.maximum(np.median(abs(d),axis=1,keepdims=True)*6,6)
    d=np.clip(d,-cap,cap)
    # Integrated clipped differences, linear detrend, Hann taper
    z=np.cumsum(d,axis=1)
    z-=np.linspace(0,1,255)[None,:,None]*(z[:, -1:]-z[:,:1])
    z-=z.mean(1,keepdims=True)
    spec=abs(np.fft.rfft(z*np.hanning(255)[None,:,None],n=256,axis=1))**2/256
    parts=[np.log1p(spec[:,a:b].mean(1)) for a,b in [(3,9),(9,18),(18,34),(34,64),(64,121)]]
    amp=np.log1p(np.mean(abs(d),1))
    f=np.c_[np.hstack(parts),amp,amp-amp.mean(1,keepdims=True)]
    fwin=np.lib.stride_tricks.sliding_window_view(f,12,axis=0)
    cov=d.transpose(0,2,1)@d/255
    cw=np.lib.stride_tricks.sliding_window_view(cov,12,axis=0)
    def logmat(a):
        s,v=np.linalg.eigh(a+np.eye(8))
        return ((v*np.log(np.maximum(s,1))[:,None,:])@v.transpose(0,2,1))[:,*np.triu_indices(8)]
    def describe(length):
        u=fwin[:,:,-length:]
        return np.c_[logmat(cw[:,:,:,-length:].mean(3)),u.mean(2),u.std(2),u.max(2),u[:,:,length//2:].mean(2)-u[:,:,:length//2].mean(2)]
    return np.c_[describe(4),describe(12)]
if __name__=='__main__':
    from learn import dev,test,b,json,joblib
    from pathlib import Path
    import hashlib
    out={}
    for m in json.load(open('../update28/manifest.json')):
        path=b.root/m['file'] if m['round']<=20 else b.root.parent/'check'/m['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==m['sha256']
        doc=json.loads(path.read_text())
        key=path.stem
        with (path.parent/doc['stream']).open('rb') as fh:
            x=np.asarray([json.loads(l)['samples'] for l in fh]).reshape(-1,8)
        out[key]=spectral(x[:len(x)//256*256])
    assert all(len(out[k])==len(x) for _,k,x,*_ in dev+test)
    joblib.dump(out,'spectral_data.joblib')
    print(len(out))
