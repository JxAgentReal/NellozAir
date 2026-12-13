"""Evaluate the PREVIOUS, unchanged 2028-prompt version on the new block, before adaptation."""
import sys
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'focus120'))
from focus import Focus
from personal import Personal, Stream, spatial, features, pattern, np, joblib, json, softmax, neural
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=1)
ds=joblib.load(out/'focus.joblib')
r=Focus()
assert not set(ds).intersection(json.load(open(out.parent/'focus120/splits.json'))['current']['train'])
m=r.model
assert not set(ds).intersection(m['training_keys'])
def pack(d):
    x,u=d[2],d[8]
    xf,uf=x.astype('f'),u.astype('f')
    g=r.gate.predict_proba(pattern(xf,uf))[:,1]
    ctx=r.verifier.predict_proba(features(xf,uf))[:,1];ctx[:16]=1
    p={'base':np.mean([clf.predict_proba(x) for clf in m['base']],axis=0),
       'tree':m['models']['tree'].predict_proba(spatial((x,u),'all')),
       'lda':m['models']['lda'].predict_proba(u)}
    z=sum(w*np.log(np.maximum(1e-5,p[k])) for k,w in m['config']['weights'].items())
    z[:,13]+=m['config']['bias']
    base=softmax(z,axis=1)
    l=xf;s=uf
    z=l[:,248:296].reshape(-1,8,6)
    b=s[:,36:92].reshape(-1,7,8)
    rel=np.c_[z.std(1),z.mean(1),np.ptp(z,axis=2),(z-z.mean(2,keepdims=True)).reshape(-1,48),(b-b.mean(2,keepdims=True)).reshape(-1,56)]
    a=np.c_[l,s,rel]
    h=np.c_[l[:,:120],l[:,248:392],s[:,:92],rel]
    logits=np.stack([[neural(w,f[:i+1]) for i in range(len(x))] for w,f in zip(r.weights,[a,h,h])])
    config=r.mix
    new=(1-config['lag'])*logits[0]+config['lag']*logits[1:].mean(0)
    prior=softmax((1-config['w'])*np.log(np.maximum(base,1e-10))+config['w']*new,axis=1)
    i=len(x)-1
    assert np.allclose(prior[i],r.classify(x[:i+1],u[:i+1]),atol=2e-6)
    return dict(base=base,prior=prior,gate=g,ctx=ctx,run=np.repeat(d[1],len(x)),label=d[9])
data=[pack(d) for d in ds.values()]
np.savez_compressed(out/'fresh.npz',**{k:np.concatenate([p[k] for p in data]) for k in data[0]})
print('checked',len(data),'streams',sum(len(p['gate']) for p in data),'ticks')
