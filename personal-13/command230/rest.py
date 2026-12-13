"""Motion vs rest, causal features only. No zero padding, session, time, or prompt features."""
import numpy as np
def features(l,s):
    a=l[:,248:392].reshape(-1,24,6)
    x=a[:,:8]; e=x.mean(1)
    u=s[:,36:92].reshape(-1,7,8)
    d=np.diff(x,axis=2)
    power=np.exp(np.clip(x,0,14))
    probs=power/(power.sum(1,keepdims=True)+1e-8)
    # Activity, spatial concentration, noise-to-signal and direction in 250ms bins.
    p=np.c_[x.std(1),e,x.max(1)-e,x.min(1)-e,(probs**2).sum(1),
        a[:,8:16].std(1),a[:,16:].mean(1),a[:,16:].std(1)]
    variants=[]
    for y in [e,x.std(1),np.abs(d).mean(1),a[:,16:].mean(1)]:
        variants.extend([y.max(1),y.min(1),y.std(1),y[:,-1]-y[:,0],
          np.abs(np.diff(y,axis=1)).mean(1),y[:,-2:].mean(1)-y[:,:2].mean(1)])
    summary=np.c_[p,*variants,d.std(1),np.abs(d).max(1),np.ptp(x,axis=2),
        np.ptp(x-e[:,None,:],axis=2).mean(1),np.ptp(a[:,16:],axis=2).mean(1),
        u.std(2),u.mean(2),u[:,5],u.max(2)-u.mean(2)]
    return np.c_[summary,l[:,:32],s[:,:36],x.reshape(-1,48),a[:,16:].reshape(-1,48)].astype('f')
def fast_predict(model,x):
    # Same fitted histogram boosting splits, evaluated as vectorized arrays for single ticks.
    nodes,intercept,scale=model
    if scale!=1: raise ValueError('incompatible scale')
    at=np.zeros(len(nodes),dtype=int);i=np.arange(len(nodes))
    for _ in range(10):
        n=nodes[i,at]
        leaf=n['is_leaf'].astype(bool)
        if leaf.all():break
        take=x[n['feature_idx']]<=n['num_threshold']
        at=np.where(leaf,at,np.where(take,n['left'],n['right']))
    else: raise ValueError('tree depth mismatch')
    return 1/(1+np.exp(-(intercept+n['value'].sum())))
