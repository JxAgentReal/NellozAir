import numpy as np
from scipy.special import softmax
def logits(p):
    return np.log(np.clip(p,1e-5,1))
def mix(p,q,params):
    a,b,c=params
    y=a*logits(p)+b*logits(q)
    y[:,13]+=c
    return softmax(y,axis=1)
