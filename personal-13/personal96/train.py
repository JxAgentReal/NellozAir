"""Only input to the nets: causal EMG features. The last 1.5 s plus up to 1 s history."""
import sys,json,time,os,hashlib
from pathlib import Path
out=Path(__file__).resolve().parent
cache=out.parents[1]/'NellozAir-FastPath/.fastpath'
sys.path[:0]=[str(cache/n) for n in ('emg-train-deps','emg-torch')]
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(3);torch.set_num_interop_threads(1)
class Network(nn.Module):
    def __init__(self,width,lags):
        super().__init__()
        self.lags=lags
        self.encode=nn.Sequential(nn.Linear(width,128),nn.LayerNorm(128),nn.GELU())
        self.mix=nn.Sequential(nn.Dropout(.25),nn.Linear(128*len(lags),128),nn.LayerNorm(128),nn.GELU(),
                               nn.Dropout(.25),nn.Linear(128,14))
    def forward(self,x):
        return self.mix(self.encode(x).flatten(1))
def dataset():
    a=dict(np.load(out/'personal.npz'))
    # Relative spatial and dynamic information at the 250ms scale.
    z=a['long'][:,248:296].reshape(-1,8,6)
    u=a['short'][:,36:92].reshape(-1,7,8)
    l=a['long']
    s=a['short']
    rel=np.c_[z.std(1),z.mean(1),np.ptp(z,axis=2),
              (z-z.mean(2,keepdims=True)).reshape(-1,48),
              (u-u.mean(2,keepdims=True)).reshape(-1,56)]
    features=[np.c_[l,s,rel],np.c_[l[:,:120],l[:,248:392],s[:,:92],rel]]
    return a,features
def fit(tag,kind,seed,a,feats):
    start=time.monotonic()
    sp=json.load(open(out/'splits.json'))[tag]
    starts=np.r_[0,np.cumsum(a['lens'])]
    lookup={k:np.arange(starts[i],starts[i+1]) for i,k in enumerate(a['ids'])}
    lags=[0] if kind==0 else [0,2,4,6,8]
    loc=np.concatenate([np.maximum(lookup[k][:,None]-lags,lookup[k][0]) for k in a['ids']])
    tr=np.concatenate([lookup[k] for k in sp['train']])
    tr=tr[(a['y'][tr]>=0)&a['valid'][loc[tr]].all(1)]
    test=np.concatenate([lookup[k] for k in sp['test']])
    torch.manual_seed(seed)
    x=torch.from_numpy(feats[kind])
    mean=x[tr].mean(0);std=x[tr].std(0).clamp(min=1e-4)
    x=((x-mean)/std).clamp(-5,5)
    assert torch.isfinite(x).all()
    ids=torch.from_numpy(loc).long()
    y=torch.from_numpy(a['y']).long()
    model=Network(x.shape[1],lags)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    pos=tr[a['y'][tr]!=13];neg=tr[a['y'][tr]==13]
    epochs=18
    batches=[]
    for epoch in range(epochs):
        model.train()
        order=torch.cat([torch.from_numpy(pos),torch.from_numpy(neg)[torch.randperm(len(neg))[:len(pos)]]])
        order=order[torch.randperm(len(order))]
        for g in opt.param_groups:g['lr']=.00018+.0024*(1+np.cos(epoch*np.pi/epochs))/2
        total=0.
        for ix in order.split(512):
            z=x[ids[ix]]
            z=F.dropout(z,.11,training=True)+.08*torch.randn_like(z[:,:1])
            opt.zero_grad(set_to_none=True)
            outp=model(z)
            loss=F.cross_entropy(outp,y[ix],label_smoothing=.018)
            loss.backward();opt.step()
            total+=float(loss.detach())*len(ix)
        batches.append(total/len(order))
    model.eval()
    with torch.no_grad():logits=torch.cat([model(x[i]) for i in ids[test].split(1024)])
    name=f'{tag}_net{kind}_{seed}'
    torch.save(dict(state=model.state_dict(),mean=mean,std=std,kind=kind,lags=lags,seed=seed,loss=batches,train=sp['train']),out/(name+'.pt'))
    np.save(out/(name+'.npy'),logits.numpy())
    print(name,len(tr),round(batches[-1],4),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    a,x=dataset()
    for tag in sys.argv[1:]:
        for kind,seed in [(0,551),(1,552),(1,553)]:
            fit(tag,kind,seed,a,x)
