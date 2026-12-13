"""Relax only for high-confidence wiggles. All original evidence checks and votes remain."""
import numpy as np
from engine import candidate
def selective(p,trig,level,params,context):
    k,v,s=candidate(p,trig,level,params,context)
    eligible=(k==10)&(v>=.95)&(context>=.50)&(context<.80)
    if np.any(eligible):
        _,_,adjusted=candidate(p,trig,level,params,np.where(eligible,.80,context))
        s=np.where(eligible,adjusted,s)
    return k,v,s
