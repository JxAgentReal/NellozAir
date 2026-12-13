from worker import Frozen,ROOT,joblib,np
d=Frozen()
j=d.params['classes'].index('peace')
for source in ['gestures','daily']:
 data=joblib.load(ROOT.parent/'round60'/(source+'.joblib'))
 x=np.concatenate([a[2] for a in data])
 q=np.average([m.predict_proba(x) for m in d.params['models']],axis=0,weights=d.params['weights'])
 print(source,len(q),flush=True)
 for threshold in (.40,.45,.50,.65):
  start=tp=fp=fn=0
  for _,key,x,t,events,valid,_ in data:
   a=q[start:start+len(t)]
   start+=len(t)
   gold=[s for s,k in events if k==j]
   until=-1
   held=False
   release=0
   for i in range(3,len(t)):
    if held:
     release=0 if a[i].argmax()==j else release+1
     if release>=3:held=False
    if held or t[i]<until or not valid[i-3:i+1].all():continue
    group=a[i-3:i+1]
    if (group.argmax(1)==j).all() and group[:,j].min()>=.30 and group[:,j].mean()>=threshold and (group[:,j]>=threshold).sum()>=2:
     until=t[i]+3
     held=True
     release=0
     match=next((s for s in gold if 0<=t[i]-s<=2.125),None)
     if match is None:fp+=1
     else:tp+=1;gold.remove(match)
   fn+=len(gold)
  print(threshold,tp,fp,fn,flush=True)
