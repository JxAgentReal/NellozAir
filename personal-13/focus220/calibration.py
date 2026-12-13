"""Regularized class intercepts + confidence adjustment for background. No test subject or stream used for fitting."""
import numpy as np
from scipy.special import softmax,logit,logsumexp
from scipy.optimize import minimize
def design(intent,context):
    # Low intent implies more background. Clip excessive scores.
    return np.stack([-logit(np.clip(x,.02,.98)) for x in (intent,context)],axis=-1)
def transform(q,g,c,weights):
    w=np.asarray(weights)
    logits=w[0]*np.log(np.maximum(q,1e-12))+w[3:]
    logits[...,13]+=design(g,c)@w[1:3]
    return softmax(logits,axis=-1)
def fit(q,g,c,y,day,penalty,robust):
    keep=y>=0
    q=q[keep];X=design(g[keep],c[keep]);y=y[keep];day=day[keep]
    logp=np.log(np.maximum(q,1e-12))
    Y=np.eye(14)[y];idx=np.where(day,14,y)
    counts=np.bincount(idx,minlength=15)
    assert (counts>0).all()
    # Gesture classes, gaps and continuous negative captures all enter the loss.
    prior=np.r_[np.full(13,.68/13),.12,.20]
    target=np.r_[1.,0.,0.,np.zeros(14)]
    reg=penalty*np.r_[.4,.15,.15,np.full(13,1/13),.05]
    def risk(w):
        logits=w[0]*logp+w[3:]
        logits[:,13]+=X@w[1:3]
        lp=logits-logsumexp(logits,axis=1,keepdims=True)
        loss=-lp[np.arange(len(y)),y]
        group=np.bincount(idx,weights=loss)/counts
        combined=(1-robust)*prior+robust*softmax(group*6)
        obj=(1-robust)*np.dot(prior,group)+robust*logsumexp(group*6)/6
        dl=(np.exp(lp)-Y)*(combined/counts)[idx,None]
        grad=np.r_[(dl*logp).sum(),dl[:,13]@X,dl.sum(0)]
        return obj+np.dot(reg,(w-target)**2),grad+2*reg*(w-target)
    sol=minimize(risk,target,method='L-BFGS-B',bounds=[(.65,1.3),(0.,.6),(0.,.6)]+[(-.85,.85)]*13+[(-1.,1.)],jac=True)
    assert sol.success
    return sol.x.tolist()
