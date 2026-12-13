"""CPU training of three causal Nelloz research heads and validation-only selection."""
from prepare import *
import math, argparse, torch
from torch import nn
from torch.nn import functional as F
from compare_meta_gesture_heads import load_head
from train_meta_gesture_head import probabilities
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
cfg=read('protocol.json')
assert SEED==cfg['seed']
REF={'S0':TEACHER/'gesture-head.npz','causal':TEACHER/'causal-gesture-head.npz',
     '12k':OUT.parent/'NellozAir-Meta-12000-Zwischenbenchmark.npz'}
def stabilize(p,clock):
    continuous=np.diff(clock)==1
    ready=np.flatnonzero(continuous[:-1]&continuous[1:])+2
    for j in (0,1,2,3,4,5,6,10):
        x=p[:,j]
        x[ready]=.6*x[ready]+.3*x[ready-1]+.1*x[ready-2]
    return p
def log(*args):
    print(*args,flush=True)
    with (OUT/'training.log').open('a',encoding='utf8') as fp:
        print(time.strftime('%Y-%m-%d %H:%M:%S'),*args,file=fp)
def average_precision(y,p,calibrate=True):
    y=np.ascontiguousarray(y);p=np.ascontiguousarray(p)
    assert np.isfinite(p).all()
    order=np.argsort(-p)
    r=p[order]
    hits=np.cumsum(y[order],dtype='i4')
    if not hits[-1]:return None,1.01
    ends=np.r_[np.flatnonzero(r[:-1]!=r[1:]),len(y)-1]
    h=hits[ends]
    added=np.diff(h,prepend=0)
    good=np.flatnonzero(added)
    j=ends[good]
    ap=np.sum(added[good]*(h[good]/(j+1)))/hits[-1]
    if not calibrate:return float(ap),None
    i=j[np.argmax(1.25*h[good]/(j+1+.25*hits[-1]))]
    return float(ap),float(r[i])
def scores(y,p):
    per,th=zip(*(average_precision(yt,pt) for yt,pt in zip(y.T,p.T,strict=True)))
    return {'mAP':float(np.mean(per)) if all(x is not None for x in per) else None,'AP':dict(zip(POSES,per)),'thresholds':list(th)}
def expanded(x):
    return torch.cat([x,x[:,120:140]-x[:,100:120],x[:,120:140]-x[:,80:100]],dim=1)
class ScaledHead(nn.Module):
    def __init__(self,widths):
        super().__init__()
        self.register_buffer('mean',torch.zeros(298))
        self.register_buffer('inv',torch.ones(298))
        layers=[];d=298
        for w in widths:
            layers.extend([nn.Linear(d,w),nn.LayerNorm(w),nn.GELU(),nn.Dropout(.13)])
            d=w
        self.layers=nn.Sequential(*layers,nn.Linear(d,13))
    def forward(self,x):
        z=((expanded(x)-self.mean)*self.inv).clamp_(-6,6)
        if self.training:z=z+torch.randn_like(z)*.035
        return self.layers(z)
def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x,dtype='f'))
def load(name):
    if name in REF:
        net,th=load_head(REF[name])
        return net.eval(),th
    obj=torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True)
    net=ScaledHead(obj['widths'])
    net.load_state_dict(obj['state'])
    return net.eval(),None
@torch.inference_mode()
def predict(net,x):
    if not isinstance(net,ScaledHead):return probabilities(net,x[:,:140].reshape(-1,7,20))
    net.eval()
    return torch.cat([net(a.float()).sigmoid() for a in x.split(4096)]).numpy()
def val_subset():
    v=data('validation')
    count=sum(row[3] for row in read('validation.json')['records'][:320])
    return tensor(v[:count]['x']),v[:count]['y'].copy()
def preflight():
    from train_meta_gesture_head import validation_roster,roster
    assert sha(TEACHER/'model.safetensors')=='95370f617756916c17b3c0d3d3f2f6fefd40f0f7c5236051cec4048ae92e64fd'
    assert sha(REF['S0'])==read_old()['reference_sha256']
    v=read('validation.json'); assert set(v['subjects'])<=validation_roster(ARCH)
    assert not validation_roster(ARCH)&roster(ARCH)
    initial={'protocol':sha(OUT/'protocol.json'),'sources':sha(OUT/'source_manifest.json'),
             'historical':{k:sha(p) for k,p in REF.items()},'teacher':sha(TEACHER/'model.safetensors')}
    if (OUT/'frozen.json').exists():assert initial==read('frozen.json')
    else:write('frozen.json',initial)
    x,y=val_subset()
    assert y.any(0).all()
    log('monitor',len(y),'frames, positives',y.sum(0).tolist())
    info={}
    for name in REF:
        net,_=load(name)
        s=scores(y,predict(net,x))
        info[name]=s
        log('monitor reference',name,round(s['mAP'],6))
    write('monitor_references.json',info)
def read_old():
    return json.loads((OUT.parent/'Nelloz-Orchestrator-003'/'streaming.json').read_text(encoding='utf8'))
def fit(name):
    from train_meta_gesture_head import validation_roster,roster
    meta=read('train.json');assert not set(meta['subjects'])&(validation_roster(ARCH)|roster(ARCH))
    a=data('train');n=len(a);assert meta['kept']==n
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    xval,yval=val_subset()
    widths=cfg['widths'][name]
    net=ScaledHead(widths)
    # The source files are already ordered by seeded hash, independently of labels.
    ref=expanded(tensor(a[:131072]['x']))
    net.mean.copy_(ref.mean(0))
    net.inv.copy_(ref.std(0).clamp(min=.045).reciprocal())
    del ref
    pos=np.array(meta['kept_counts'])
    w=tensor(np.sqrt((n-pos)/np.maximum(pos,1)).clip(1,28))
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['peak_lr'],weight_decay=.012,foreach=True)
    batch=cfg['batch']; block=batch*32;epochs=cfg['epochs']
    steps=math.ceil(n/batch)
    warm=min(100,steps//5)
    params=sum(p.numel() for p in net.parameters())
    curve=[];best=-1; chosen=0
    start=time.monotonic()
    log(name,'parameters',params,'rows',n,'steps/epoch',steps)
    for epoch in range(epochs):
        net.train()
        order=rng.permutation(np.arange(0,n,block))
        j=0; losses=[]
        for bi,offset in enumerate(order):
            sub=a[offset:offset+block]
            idx=torch.from_numpy(rng.permutation(len(sub)))
            xb=tensor(sub['x'])[idx]; yb=tensor(sub['y'])[idx]
            for x,y in zip(xb.split(batch),yb.split(batch),strict=True):
                t=epoch*steps+j
                scale=(t+1)/warm if t<warm else .07+.93*.5*(1+math.cos(math.pi*(t-warm)/(epochs*steps-warm)))
                opt.param_groups[0]['lr']=scale*cfg['peak_lr']
                opt.zero_grad(set_to_none=True)
                loss=F.binary_cross_entropy_with_logits(net(x),y,pos_weight=w)
                loss.backward();opt.step()
                losses.append(loss.item());j+=1
            if (bi+1)%10==0 or bi==len(order)-1:
                log(name,epoch+1,j,'/',steps,'loss',round(float(np.mean(losses[-320:])),5),'s',round(time.monotonic()-start,1))
            if bi+1 in [len(order)//2,len(order)]:
                report=scores(yval,predict(net,xval))
                point=dict(epoch=epoch+1,step=t+1,elapsed_s=round(time.monotonic()-start,2),loss=float(np.mean(losses)),**report)
                curve.append(point)
                log(name,'monitor mAP',round(point['mAP'],6),'step',t+1)
                if point['mAP']>best:
                    best=point['mAP'];chosen=t+1
                    tmp=OUT/(name+'.part')
                    torch.save(dict(state=net.state_dict(),widths=widths,step=chosen,seed=SEED,poses=list(POSES),
                                    config_sha256=sha(OUT/'protocol.json')),tmp)
                    tmp.replace(OUT/(name+'.pt'))
                write(name+'_curve.json',dict(parameters=params,selected_step=chosen,training_rows=n,weights=w.tolist(),
                     validation_frames=len(yval),history=curve,complete=(epoch+1==epochs and j==steps)))
                net.train()
    log(name,'complete',round(best,6),'s',round(time.monotonic()-start,1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stages',nargs='*',default=list(cfg['widths']))
    opts=p.parse_args()
    preflight()
    if opts.stages:
        while not (OUT/'train.json').is_file():time.sleep(2)
        for stage in opts.stages:
            if (OUT/(stage+'_curve.json')).exists() and read(stage+'_curve.json')['complete']:continue
            fit(stage)
