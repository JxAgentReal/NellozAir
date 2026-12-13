"""Causal evidence for supporting a command. No future samples or recording metadata."""
import numpy as np
def apply(p,score,activity,rule):
    # Keep posterior unchanged for high-activity windows. A negative score vetoes the current trigger.
    p=p.copy()
    p[...,13]*=np.exp(rule['strength']*np.maximum(0.,1.-np.asarray(activity)/.8))
    p/=p.sum(axis=-1,keepdims=True)
    return p,np.where(activity<rule['min_activity'],-abs(score),score)

