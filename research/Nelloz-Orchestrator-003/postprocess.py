import json
from pathlib import Path
import numpy as np
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.with_name("Nelloz-Orchestrator-002")))
from bench import split_scores
from pilot import POSES, thresholds_for

def decode(p,f,r,t,margin,cooldown):
    state=np.zeros(len(t),bool)
    remaining=np.zeros(len(t),int)
    out=np.empty_like(p,dtype=bool)
    for i,score in enumerate(p):
        if i==0 or r[i]!=r[i-1] or f[i]!=f[i-1]+1:
            state[:]=False
            remaining[:]=0
        old=state.copy()
        state=np.where(state,score>=t-margin,(score>=t)&(remaining==0))
        remaining=np.maximum(remaining-1,0)
        remaining[old&~state]=cooldown
        out[i]=state
    return out

def main():
    result={}
    for arm in ("S0","S5"):
        data=dict(np.load(OUT/(arm+"-predictions.npz")))
        val=data["fold"]=="validation"
        test=data["fold"]=="test"
        p,y,f,r=(data[k] for k in ("scores","labels","frames","record_id"))
        t=np.asarray(thresholds_for(p[val],y[val])[0])
        options=[]
        for margin,cd in ((0,0),(.03,2),(.05,4)):
            for offset in (0,.05,.10,.20):
                cut=np.minimum(t+offset,1.01)
                decoded=decode(p[val],f[val],r[val],cut,margin,cd)
                m=split_scores(y[val],decoded,.5,f[val],r[val])
                options.append((m,margin,cd,offset,cut))
        m,margin,cd,offset,cut=max(options,key=lambda a:a[0]["F1"])
        q=decode(p[test],f[test],r[test],cut,margin,cd)
        result[arm]={"validation_grid":[dict(metrics=m,margin=a,cooldown_bins=b,offset=c) for m,a,b,c,_ in options],
            "selected":{"thresholds":dict(zip(POSES,cut.tolist())),"margin":margin,"cooldown_bins":cd,
                        "validation":m,"test":split_scores(y[test],q,.5,f[test],r[test])}}
        np.savez_compressed(OUT/(arm+"-postprocess.npz"),active=q,frames=f[test],record_id=r[test],labels=y[test])
    (OUT/"postprocessing.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
