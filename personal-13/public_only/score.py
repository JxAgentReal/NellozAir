import numpy as np,json
from sklearn.metrics import average_precision_score,precision_recall_curve,f1_score
from pathlib import Path
here=Path(__file__).resolve().parent
a=np.load(here/'pose-val.npz');b=np.load(here/'pose-test.npz')
names='point peace grip spread one two three little-tap ring-tap middle-snap wiggle curl-flow extend-flow'.split()
assert set(a['user']).isdisjoint(b['user'])
assert len(set(a['user']))==14 and len(set(b['user']))==19
out=dict(val_users=14,test_users=19,classes={},test_windows=len(b['user']))
for i,name in enumerate(names):
    p,r,t=precision_recall_curve(a['truth'][:,i],a['prob'][:,i])
    cut=t[np.argmax((2*p*r/(p+r+1e-10))[:-1])]
    y=b['truth'][:,i];pred=b['prob'][:,i]
    out['classes'][name]=dict(threshold=float(cut),AP=float(average_precision_score(y,pred)),F1=float(f1_score(y,pred>=cut)),positives=int(y.sum()),positive_people=len(set(b['user'][y])))
out['macroAP']=float(np.mean([v['AP'] for v in out['classes'].values()]))
out['macroF1']=float(np.mean([v['F1'] for v in out['classes'].values()]))
out['limitations']='Sampled motion windows with pose-derived stage-gated proxies. No direct physical labels. Public checkpoint and historical test set. No test threshold selection.'
(here/'pose_scores.json').write_text(json.dumps(out,indent=2))
print(out['macroAP'],out['macroF1'],[(k,round(v['AP'],3),v['positive_people']) for k,v in out['classes'].items()])
