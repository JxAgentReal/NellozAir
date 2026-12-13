"""Warm-start the three historical heads, keep motion frozen, sample only the training partitions."""
import sys,json,time
from pathlib import Path
out=Path(__file__).resolve().parent
src=out.parent/'adapt240'
sys.path[:0]=[str(out.parent/n) for n in ('personal96','focus220')]
import train
from train import np,torch,nn,F,Network
from motion_features import motion_features
s=(out.parent/'focus220/motion_train.py').read_text()
exec(s[s.index("class Motion("):s.index("def fit(")])
extra=dict(np.load(out/'extra.npz'))
h=np.load(src/'personal.npz')
hist=json.load(open(src/'splits.json'))['full']
def bounds(a):
    starts=np.r_[0,np.cumsum(a['lens'])]
    return {k:np.arange(starts[i],starts[i+1]) for i,k in enumerate(a['ids'])}
old=bounds(h);new=bounds(extra)
assert set(hist['train']).isdisjoint(new)
rng=np.random.default_rng(260)
train_lookup=np.concatenate([old[k] for k in hist['train']])
# Keep an entire historical session fragment around each sampled example for the lagged heads.
whole=np.array([k in hist['train'] for k in h['ids']])
n=len(train_lookup)
a={k:np.concatenate([h[k][np.repeat(whole,h['lens'])],extra[k]]) for k in ('long','short','y','valid','day')}
a['lens']=np.r_[h['lens'][whole],extra['lens']]
starts=np.repeat(np.r_[0,np.cumsum(a['lens'])[:-1]],a['lens'])
ix=np.arange(len(starts))
valid=a['valid']&(a['y']>=0)
oldpos=np.where(valid&(ix<n)&(a['y']<13))[0]
oldneg=np.where(valid&(ix<n)&(a['y']==13))[0]
tag=np.repeat(extra['parts'],extra['lens'])
focus=n+np.where((tag=='train')&(extra['y']>=0)&(extra['y']<13))[0]
idle=n+np.where((tag=='train')&(extra['y']==13))[0]
day=n+np.where(tag=='negative')[0]
assert len(focus)>420 and len(day)==3338
assert not set(np.r_[focus,idle,day]-n).intersection(np.where(np.isin(tag,['test','control','dev','daily']))[0])
y=torch.from_numpy(a['y']).long()
s=(out.parent/'personal96/train.py').read_text()
exec('def make(a):\n'+s[s.index('    # Relative'):s.index('def fit(')])
_,feats=make(a)
print('windows',*(len(x) for x in (oldpos,oldneg,focus,idle,day)),flush=True)
def load(net,w):
    net.load_state_dict({k:torch.from_numpy(w[k]) for k in net.state_dict()})
    return net.eval()
def predict(net,x,loc):
    net.eval()
    with torch.no_grad():return torch.cat([net(x[j]) for j in loc[n:].split(512)]).numpy()
def prep(w,feat):
    x=torch.from_numpy(feat.astype('f',copy=False))
    x=((x-torch.from_numpy(w['mean']))/torch.from_numpy(w['std'])).clamp(-5,5)
    loc=torch.from_numpy(np.maximum(ix[:,None]-w['lags'],starts[:,None])).long()
    return x,loc
w=dict(np.load(src/'motion/full-head.npz'))
x,loc=prep(w,motion_features(a['long'],a['short']))
net=load(Motion(x.shape[1]),w)
del x
assert json.load(open(out/"choice.json"))=={"name":"last6","gate":"240"}
split=np.repeat(np.array([0]*6+[1]*6+[2]*8+[-1]*(len(extra['lens'])-20)),extra['lens'])
np.save(out/'folds.npy',split)
for fold in [0,1,2,3]:
    allowed=(split>=0)&(split!=fold)
    focus=n+np.where(allowed&(extra['y']>=0)&(extra['y']<13))[0]
    idle=n+np.where(allowed&(extra['y']==13))[0]
    assert set(split[focus-n])==({0,1,2}-{fold})
    code=f"fold{fold}" if fold!=3 else "full"
    variants={code:(False,.00085,80,40)}
    print(code, len(focus),flush=True)
    for kind,seed in [(0,551),(1,552),(1,553)]:
        w=dict(np.load(src/f'full-head{seed}.npz'))
        x,loc=prep(w,feats[kind])
        for name,(update,rate,positive,negative) in variants.items():
            torch.manual_seed(seed)
            rng=np.random.default_rng(seed)
            net=load(Network(x.shape[1],list(w['lags'])),w)
            if name=='last':np.save(out/f'base-{seed}.npy',predict(net,x,loc))
            if not update:
                for param in net.encode.parameters():param.requires_grad_(False)
            opt=torch.optim.AdamW(net.parameters(),lr=rate,weight_decay=.025)
            losses=[]
            for epoch in range(6):
                net.train()
                for group in opt.param_groups:group['lr']=rate*(1-epoch*.14)
                history=[]
                for _ in range(18):
                    ids=np.concatenate([rng.choice(pool,count) for pool,count in [(oldpos,160),(oldneg,96),(focus,positive),(idle,28),(day,negative)]])
                    z=x[loc[ids]]
                    z=F.dropout(z,.07,training=True)+.05*torch.randn_like(z[:,:1])
                    opt.zero_grad(set_to_none=True)
                    loss=F.cross_entropy(net(z),y[ids],label_smoothing=.018)
                    loss.backward();opt.step()
                    history.append(loss.item())
                losses.append(np.mean(history))
                if epoch==5:
                    stem=out/f'{name}-{seed}'
                    np.save(stem.with_suffix('.npy'),predict(net,x,loc))
                    np.savez(stem.with_suffix('.npz'),mean=w['mean'],std=w['std'],lags=w['lags'],**{k:v.numpy() for k,v in net.state_dict().items()})
            (out/f'{name}-{seed}-loss.json').write_text(json.dumps(losses))
            print(name,seed,np.round(losses,4),flush=True)