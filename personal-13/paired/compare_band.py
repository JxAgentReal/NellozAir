"""Matched real personal band data only. Fixed historical policies, no fitting."""
import json,joblib,os,numpy as np,hashlib
from pathlib import Path
from sklearn.metrics import average_precision_score
from collections import Counter
out=Path(__file__).resolve().parent
p=out.parent/'three_stage';pub=out.parent/'public_only'
personal=json.load(open(p/'variants_results.json'))
sets=json.load(open(p/'splits.json'));sets['nodaily']=json.load(open(p/'nodaily_split.json'))
params=json.load(open(pub/'band_eval.json'));labels=params['labels'];thr=np.array(params['thresholds'])
gate=joblib.load(pub/'background.joblib')
db=joblib.load(p/'cache.joblib')
def match(ts,y,e,ok):
    used=set();events=[];lat=[]
    for s,k,v in zip(ts,y,ok):
        if k<0 or not v:continue
        j=next((i for i,(start,c) in enumerate(e) if i not in used and 0<=s-start<=2.125),None)
        true=13
        if j is not None:
            used.add(j);start,true=e[j]
            if k==true:lat.append((s-start)*1000)
        events.append([float(s),int(true),int(k)])
    for i,(s,c) in enumerate(e):
        if i not in used:events.append([float(s),int(c),13])
    return events,lat
def business(q,g,t,cut=.5,votes=2):
    k=(q/thr).argmax(1);k[(q.max(1)<0)|(q[np.arange(len(k)),k]<thr[k])|(g<cut)]=-1
    ys=np.full(len(k),-1)
    prev=last=-1;block=-1;count=0
    for i,c in enumerate(k):
        count=1 if c!=prev else count+1;prev=c
        if last!=c:last=-1
        if c<0 or c==last or count<votes or t[i]<block:continue
        last=c;block=t[i]+1.7;ys[i]=c
    return ys
def metrics(events,lat):
    mat=np.zeros((14,14),int)
    for k,s,i,j in events:mat[i,j]+=1
    hit=int(mat.trace());fp=int(mat[:,:13].sum()-hit);fn=int(mat[:13].sum()-hit)
    def div(x,y):return x/y if y else None
    def score(a,b,c):return dict(TP=a,FP=b,FN=c,precision=div(a,a+b),recall=div(a,a+c),F1=div(2*a,2*a+b+c))
    per={name:score(int(mat[i,i]),int(mat[:,i].sum()-mat[i,i]),int(mat[i].sum()-mat[i,i])) for i,name in enumerate(labels)}
    return dict(**score(hit,fp,fn),classes=per,macro_F1=float(np.mean([v['F1'] for v in per.values() if v['F1'] is not None])) if hit+fn else None,latency=np.percentile(lat,[50,95]).tolist() if lat else None,confusion=mat.tolist())
def have(k):
    z=np.load(out/'public'/(k+'.npz'))
    return z['q'],z['t'],z['x']
res={};raw={}
for tag in ['current','nodaily','transfer','dev']:
    keys=sets[tag]['test'];pos=0
    personal_q=np.load(p/(tag+'.npy'))
    qq,tt,xx=zip(*(have(k) for k in keys))
    gg=gate.predict_proba(np.vstack(xx))[:,1]
    gates=np.split(gg,np.cumsum(list(map(len,tt)))[:-1])
    variants=['baseline','rapid','primary','adaptive','strict','public_only','public_no_gate','public_65','public_80','public_90']
    accum={a:{b:([],[]) for b in ['gestures','daily','all']} for a in variants}
    times={a:0 for a in ['gestures','daily','all']}
    aligned=[]
    for k,q,t,g in zip(keys,qq,tt,gates):
        _,_,_,clock,e,valid,day,*_=db[k]
        section='daily' if day.all() else 'gestures'
        assert day.all() or not day.any()
        times[section]+=int(valid.sum())/8;times['all']+=int(valid.sum())/8
        ix=np.searchsorted(clock,t,side='right')-1
        common=(ix>=0)&(t<clock[-1]+.125)&valid[ix]
        last=np.searchsorted(t,clock,'right')-1
        assert last.min()>=0 and np.max(clock-t[last])<.08
        aligned.append((k,db[k][9],personal_q[pos:pos+len(clock),:13],q[last],day))
        pos+=len(clock)
        for a in variants:
            if a.startswith('public'):
                cut,v={'public_only':(.5,2),'public_no_gate':(0,2),'public_65':(.65,3),'public_80':(.8,4),'public_90':(.9,5)}[a]
                detected=business(q,g,t,cut,v)
                ev,lat=match(t,detected,e,common)
            else:
                evs=[v for v in personal[tag][a]['events'] if v['run']==k and v['predicted'] is not None]
                ev,lat=match([v['seconds'] for v in evs],[v['predicted'] for v in evs],e,[True]*len(evs))
            for which in ['all',section]:
                accum[a][which][0].extend([[k,*v] for v in ev])
                accum[a][which][1].extend(lat)
    assert pos==len(personal_q)
    report=res[tag]=dict(seconds=times,models={},window_AP={})
    raw[tag]={}
    for a in variants:
        r=report['models'][a]={b:metrics(*v) for b,v in accum[a].items() if times[b]>0}
        raw[tag][a]=accum[a]['all'][0]
        if not a.startswith('public'):assert r['all']['confusion']==personal[tag][a]['confusion']
        if 'daily' in r:
            r['daily']['errors']=dict(Counter(labels[v[3]] for v in accum[a]['daily'][0]))
            r['daily']['per_hour']=r['daily']['FP']*3600/times['daily']
        if a in ['baseline','rapid','primary','public_only','public_80']:
            x=r['gestures'];print(tag,a,x['TP'],x['FP'],x['FN'],round(x['F1'],4),r.get('daily',{}).get('FP'),[round(u) for u in x['latency'] or []],flush=True)
    for which in ['gestures','all']:
        z=[v for v in aligned if which=='all' or not v[-1].all()]
        y=np.concatenate([v[1] for v in z]);ix=y>=0
        ap=report['window_AP'][which]={}
        for idx,a in [(2,'personal'),(3,'public_only')]:
            prob=np.vstack([v[idx] for v in z])
            values=average_precision_score((y[ix,None]==np.arange(13)).astype(int),prob[ix],average=None)
            ap[a]=dict(mAP=float(values.mean()),classes=dict(zip(labels,values.tolist())),windows=int(ix.sum()))
    print('mAP',[(a,round(v['mAP'],4)) for a,v in report['window_AP']['gestures'].items()])
    np.savez_compressed(out/(tag+'-scores.npz'),y=np.concatenate([v[1] for v in aligned]),personal=personal_q[:,:13],public=np.vstack([v[3] for v in aligned]),daily=np.concatenate([v[4] for v in aligned]),stream=np.concatenate([np.repeat(v[0],len(v[1])) for v in aligned]),time=np.concatenate([db[k][3] for k in keys]))
(out/'band_events.json').write_text(json.dumps(raw))
(out/'band_scores.json').write_text(json.dumps(res,indent=2))
