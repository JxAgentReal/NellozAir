"""One record per 125ms EMG step. Build a matched comparison to the loaded Windows detector."""
from pathlib import Path
import sys
study=Path(__file__).resolve().parent
src=study.parent/'focus220'
sys.path[:0]=[str(src),str(study.parent/'frozen67')]
from verify_actions import *
from worker import Frozen,SHA
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=1)
def write_result(k,r):
    (study/(k+'.json')).write_text(json.dumps(r,indent=2,allow_nan=False))
class Win67:
    def __init__(self,m):
        self.m=m
        self.p=m.params
    def reset(self):
        self.m.reset()
    def step(self,t,g,fn,c):
        k=self.m.decide(fn(),t)
        return names.index(k) if k else None
def build(tag,m):
    data=unpack(tag)
    pack,h,a,b,p,z,trigger=data
    ds,y,_,base,g,c,_=pack
    q=raw_posterior(tag,data)
    day=np.concatenate([d[6] for d in ds])
    raw=base
    x=np.concatenate([d[2] for d in ds])
    win=np.average([clf.predict_proba(x) for clf in m.params['models']],axis=0,weights=m.params['weights'])
    r=replay(ds,win,g,Win67(m),True,c)
    r['gesture_F1']=2*r['TP']/(2*r['TP']+r['FP']-r['daily_FP']+r['FN'])
    r['sha']=SHA
    write_result(tag+'-windows',r)
    print(tag,'67',r['TP'],r['FP'],r['FN'],r['daily_FP'],r['gesture_F1'],flush=True)
    ref=json.load(open(src/'motion'/(tag+'-final.json')))
    assert np.allclose(q,np.load(src/'motion'/(tag+'-calibrated.npz'))['calibrated'])
    # No time, run or cue IDs are inputs to either detector.
    np.savez_compressed(study/(tag+'.npz'),win=win,q=q,base=base,g=g,ctx=c,trig=trigger,
        intent=expit(z[:,14]),negative=expit(z[:,15]),day=day,y=y)
    joblib.dump([(*d[:2],None,*d[3:7]) for d in ds],study/(tag+'-streams.joblib'))
if __name__=='__main__':
    m=Frozen()
    for tag in sys.argv[1:]:build(tag,m)
