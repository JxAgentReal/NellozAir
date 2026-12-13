"""Diagnostic only, no selection on historical tests. One rule across all gestures."""
from study import *
for group in ('dev','test','full','transfer','nodaily'):
    ds,x=fetch('pilot' if group in split else group,group)
    reference=np.load(out/(group+'-230.npz'))['p']
    a=np.load(out/(group+'-240.npz'))
    # Require previous network top-1 at the time of the proposed action.
    score=np.where(reference.argmax(1)==a['k'],a['s'],-abs(a['s']))
    r=evaluate(ds,a['k'],a['v'],score,cfg,True)
    save(group+'-consensus',r)
    print(group,r['TP'],r['FP'],r['daily_FP'],r['gesture_F1'],r['cue_to_hit_ms'][0])
