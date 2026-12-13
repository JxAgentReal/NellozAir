"""One 13-output motion head. Input = predicted pose only, no stage/subject/GT as inputs."""
from pathlib import Path
import sys,json,time,os
here=Path(__file__).resolve().parent
cache=here.parents[1]/'NellozAir-FastPath/.fastpath'
sys.path[:0]=[str(cache/n) for n in ('emg-train-deps','emg-torch')]
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(3);torch.set_num_interop_threads(1)
classes='point peace grip spread one two three little-tap ring-tap middle-snap wiggle curl-flow extend-flow'.split()
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(160,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.08),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,13))
    def forward(self,x):
        return self.net(torch.cat([x[:,::2].flatten(1),5*(x[:,1::2]-x[:,:-1:2]).flatten(1),4*(x[:,-1]-x[:,0])],1))
def rows(k):
    with np.load(here/'pose'/(k+'.npz')) as z:
        keep=~np.isin(z['record'],excluded)
        return z['angles'][keep],z['y'][keep]
def fit(keys,tag):
    torch.manual_seed(701);rng=np.random.default_rng(701)
    net=Head()
    counts={};pos=[]
    for k in keys:
        with np.load(here/'pose'/(k+'.npz')) as f:y=f['y'][~np.isin(f['record'],excluded)]
        assert len(y)>0
        counts[k]=len(y)
        pos.append(y.sum(0))
    total=sum(counts.values())
    positive=np.sum(pos,axis=0)
    weight=torch.from_numpy(np.sqrt((total-positive)/np.maximum(1,positive)).clip(1,24).astype('f'))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    scale={k:(total/len(keys)/counts[k])**.5 for k in keys}
    hist=[]
    for ep in range(3):
        t=time.monotonic();losses=0;net.train()
        for g in opt.param_groups:g['lr']=[.004,.002,.0008][ep]
        for group in np.array_split(rng.permutation(keys),max(1,len(keys)//6)):
            x,y=map(np.concatenate,zip(*(rows(k) for k in group)))
            w=torch.tensor(np.concatenate([np.full(counts[k],scale[k],dtype='f') for k in group]))
            a=torch.from_numpy(x).float();b=torch.from_numpy(y).float()
            order=torch.randperm(len(a))
            for ix in order.split(4096):
                opt.zero_grad(set_to_none=True)
                scores=net(a[ix])
                loss=F.binary_cross_entropy_with_logits(scores,b[ix],weight=w[ix,None],pos_weight=weight)
                loss.backward();opt.step()
                losses+=float(loss.detach())*len(ix)
        print(tag,ep+1,len(keys),total,round(losses/total,6),int(time.monotonic()-t),flush=True)
        hist.append(losses/total)
        torch.save(dict(state=net.state_dict(),labels=classes,users=counts,loss=hist),here/(tag+'.pt'))
    return net.eval()
@torch.no_grad()
def score(net,keys,tag):
    pred=[];truth=[];user=[]
    for k in keys:
        x,y=rows(k)
        q=torch.cat([net(a.float()).sigmoid() for a in torch.from_numpy(x).split(4096)]).numpy()
        pred.append(q);truth.append(y);user.append(np.full(len(y),int(k[4:]),'i2'))
    np.savez(here/(tag+'.npz'),prob=np.vstack(pred),truth=np.vstack(truth),user=np.concatenate(user))
if __name__=='__main__':
    split=json.load(open(here/'people.json'))
    assert len(split)==193
    manifest=json.load(open(here/'pose_manifest.json'))
    seen={};excluded=[];quarantine=set()
    for i,r in sorted(enumerate(manifest),key=lambda pair:pair[1]['split']!='train'):
        if not r['kept']:continue
        if r['sha'] in seen:
            excluded.append(i);quarantine.add(r['user'])
        else:seen[r['sha']]=i
    print('duplicates',len(excluded),quarantine)
    assert quarantine=={'sub-44','sub-144'}
    rosters={tag:[k for k in split if split[k]==tag and k not in quarantine] for tag in ['train','val','test']}
    (here/'dedup.json').write_text(json.dumps(dict(omitted_record_ids=excluded,held_out_quarantined=sorted(quarantine),evaluation_rosters=rosters),indent=2))
    net=fit(rosters['train'],'pose158')
    for tag in ('val','test'):score(net,rosters[tag],'pose-'+tag)
    fit(sorted(split),'pose193')
