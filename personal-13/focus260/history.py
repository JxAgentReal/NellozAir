from pathlib import Path
import sys,inspect
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'rest250'))
import eval250 as base
from eval250 import candidate,old,np,read,frame,evaluate,json
src=inspect.getsource(candidate)
exec(src.replace("def candidate(","def shared(").replace("k==10,.80","k==10,params['risk']"))
exec(src.replace("def candidate(","def selective(").replace("k==10,.80","k==10,np.where(v>=.95,.50,.80)"))
for tag in ('transfer','nodaily','test'):
    ds,a=base.inputs(tag)
    p,l=frame(a['q'],a['trig'],a['g'],a['ctx'],a['rest'],old.cfg)
    for op in (candidate,shared,selective):
        k,v,s=op(p,a['trig'],l,old.cfg,a['ctx'])
        r=evaluate(ds,k,v,s,old.cfg,True)
        if op==candidate:assert r['events']==read(out.parent/'rest250'/f'{tag}-240.json')['events']
        print(tag,op.__name__,r['TP'],r['FP'],r['daily_FP'],r['per_class']['wiggle'])
        (out/f'prior-{tag}-{op.__name__}.json').write_text(json.dumps(r,indent=2))

