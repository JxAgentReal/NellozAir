import json,sys,numpy as np
from pathlib import Path
root=Path(sys.argv[1])
p=np.load('test.npz')
names=json.load(open('metrics.json'))['classes']
ev=json.load(open('test-events.json'))
out=[]
for d in sorted(json.load(open('manifest.json')),key=lambda d:d['round']):
 if d['round']<17:continue
 key=d['file'][:-5]
 doc=json.loads((root/d['file']).read_text())
 data=p[key]
 for j,(at,k) in enumerate(d['events']):
  if k not in [1,2,11,12]:continue
  t=data[:,0]-at
  q=data[(t>=0)&(t<=2.125)&(data[:,1]>0),3:]
  win=q.argmax(1)
  top=np.where(win==k,q[:,k],0)
  c=next(c for c in doc['cues'] if c['id']==names[k] and c['confirmed'])
  v=c['signal_quality']
  fired=[(round(a-at,2),b) for _,run,a,b,_,m in ev if run==key and -1.7<a-at<2.6]
  row=dict(round=d['round'],gesture=names[k],fired=fired,peak=round(float(q[:,k].max()),3),stable=round(float(np.minimum(top[:-1],top[1:]).max()),3),wins=[names[x] for x in win],clip_pct=round(100*max(v['clipped_fraction_by_channel']),3),ranges=v['channel_range'],cue_s=at,run=key)
  print(d['round'],names[k],fired,row['peak'],row['stable'],row['clip_pct'],row['ranges'],' '.join(map(str,win)))
  out.append(row)
Path('diagnosis.json').write_text(json.dumps(out,indent=2))
