"""Confirm that exported neural heads reproduce recorded probabilities on all 31 held-out trials before the event gate."""
from focus import *
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=1)
net=Focus()
db=joblib.load(here/'cache.joblib')
a=dict(np.load(out/'current-scores.npz'))
keys=json.load(open(out/'splits.json'))['current']['test']
compiled=[]
for key in keys:
    d=db[key]
    x=d[2].astype(float);u=d[8].astype(float)
    log=[]
    for i in range(len(x)):
        l=x[max(0,i-8):i+1].astype('f')
        s=u[max(0,i-8):i+1].astype('f')
        z=l[:,248:296].reshape(-1,8,6)
        b=s[:,36:92].reshape(-1,7,8)
        rel=np.c_[z.std(1),z.mean(1),np.ptp(z,axis=2),(z-z.mean(2,keepdims=True)).reshape(-1,48),(b-b.mean(2,keepdims=True)).reshape(-1,56)]
        now=neural(net.weights[0],np.c_[l,s,rel])
        h=np.c_[l[:,:120],l[:,248:392],s[:,:92],rel]
        hist=.5*(neural(net.weights[1],h)+neural(net.weights[2],h))
        log.append(.5*(now+hist))
    compiled.append(np.stack(log))
base=np.load(here/'current.npy')
r=softmax(.65*np.log(np.maximum(base,1e-10)) +.35*np.concatenate(compiled),axis=1)
err=float(np.max(abs(a['refit']-r)))
assert err<2e-6 and np.array_equal(a['refit'].argmax(1),r.argmax(1))
for tag in ['prior','refit']:
    model=json.load(open(out/'current.json'))[tag]
    for i,(name,cls) in enumerate(model['per_class'].items()):
        sel=a['y']==i
        scores=a['prior'] if tag=='prior' else r
        assert np.isclose(1/np.prod(scores[sel,i]**(1/sel.sum())),cls['PPL'],rtol=1e-5)
doc=dict(ticks=len(r),classes=r.shape[1],max_abs_probability_error=err,all_argmax_equal=True,checked_ppl=True)
print(doc)
(out/'verified-probabilities.json').write_text(json.dumps(doc,indent=2))
