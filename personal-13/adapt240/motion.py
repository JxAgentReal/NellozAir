"""Separate intent and context outputs. No model selection or early stopping on test streams."""
import sys,json,time
from pathlib import Path
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parent/'personal96'))
from train import np,torch,nn,F
sys.path.insert(0,str(src.parent/"focus220"))
from motion_features import motion_features
out=src/'motion'
out.mkdir(exist_ok=True)
splits=json.load(open(src/'splits.json'))
a=dict(np.load(src/'personal.npz'))
starts=np.r_[0,np.cumsum(a['lens'])]
lookup={k:np.arange(starts[i],starts[i+1]) for i,k in enumerate(a['ids'])}
lags=[0,3,7]
loc=np.concatenate([np.maximum(lookup[k][:,None]-lags,lookup[k][0]) for k in a['ids']])
xx=torch.from_numpy(motion_features(a['long'],a['short']).astype('f'))
class Motion(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(width,112),nn.LayerNorm(112),nn.GELU())
        self.mix=nn.Sequential(nn.Dropout(.18),nn.Linear(112*4,144),nn.LayerNorm(144),nn.GELU(),
                               nn.Dropout(.20),nn.Linear(144,16))
    def forward(self,x):
        z=self.encode(x)
        return self.mix(torch.cat([z.flatten(1),z[:,0]-z[:,2]],dim=1))
def fit(tag):
    start=time.monotonic()
    sp=splits[tag]
    torch.manual_seed(22013)
    tr=np.concatenate([lookup[k] for k in sp['train']])
    tr=tr[(a['y'][tr]>=0)&a['valid'][loc[tr]].all(1)]
    test=np.concatenate([lookup[k] for k in sp['test']])
    assert not np.intersect1d(tr,test).size
    mean=xx[tr].mean(0);std=xx[tr].std(0).clamp(min=1e-4)
    x=((xx-mean)/std).clamp(-5,5)
    assert torch.isfinite(x).all()
    ids=torch.from_numpy(loc).long()
    y=torch.from_numpy(a['y']).long()
    day=torch.from_numpy(a['day']).bool()
    model=Motion(x.shape[1])
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.03)
    groups=[torch.as_tensor(tr[a['y'][tr]<13]),torch.as_tensor(tr[a['day'][tr]]),torch.as_tensor(tr[(a['y'][tr]==13)&~a['day'][tr]])]
    weights=torch.bincount(y[groups[0]],minlength=14).float().clamp(min=1)
    weights[:-1]=(weights[:-1].mean()/weights[:-1])**.6
    weights[-1]=1.
    epochs=18
    batches=[]
    for epoch in range(epochs):
        model.train()
        order=[groups[0]]
        for neg in groups[1:]:
            order.append(neg[torch.randperm(len(neg))[:len(groups[0])//2]])
        order=torch.cat(order)
        order=order[torch.randperm(len(order))]
        for g in opt.param_groups:g['lr']=.00012+.0023*(1+np.cos(epoch*np.pi/epochs))/2
        total=0.
        for ix in order.split(512):
            z=x[ids[ix]]
            z=F.dropout(z,.10,training=True)+.10*torch.randn_like(z[:,:1])
            opt.zero_grad(set_to_none=True)
            outp=model(z)
            gesture=(y[ix]<13)
            valid=gesture|day[ix]
            category=F.cross_entropy(outp[:,:14],y[ix],weight=weights,label_smoothing=.018)
            intent=F.binary_cross_entropy_with_logits(outp[:,14],gesture.float())
            background=F.binary_cross_entropy_with_logits(outp[valid,15],gesture[valid].float(),pos_weight=torch.tensor(.5))
            loss=category+.55*intent+.45*background
            loss.backward();opt.step()
            total+=float(loss.detach())*len(ix)
        batches.append(total/len(order))
    model.eval()
    with torch.no_grad():logits=torch.cat([model(x[i]) for i in ids[test].split(1024)])
    torch.save(dict(state=model.state_dict(),mean=mean,std=std,lags=lags,seed=22013,loss=batches,train=sp['train']),out/(tag+'.pt'))
    np.save(out/(tag+'.npy'),logits.numpy())
    np.savez(out/(tag+'-head.npz'),mean=mean.numpy(),std=std.numpy(),lags=lags,**{n:v.numpy() for n,v in model.state_dict().items()})
    print(tag,len(tr),round(batches[-1],4),round(time.monotonic()-start,1),flush=True)
for t in sys.argv[1:]:fit(t)
