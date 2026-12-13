import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, json, joblib, hashlib, sys
from pathlib import Path
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

root=Path(sys.argv[1])
names='point peace grip spread one two three little-tap ring-tap middle-snap wiggle curl-flow extend-flow everyday'.split()
# 12 blocks of 125 ms. Each prediction uses only samples ending before its timestamp.
def features(x):
    z=x.reshape(-1,256,8).astype(float)
    z-=z.mean(axis=1,keepdims=True)
    s=np.log1p(z.std(axis=1))
    v=np.log1p(np.diff(z,axis=1).std(axis=1))
    c=z.transpose(0,2,1)@z/256
    d=np.sqrt(np.diagonal(c,axis1=1,axis2=2)+1)
    r=(c/d[:,:,None]/d[:,None,:])[:,*np.triu_indices(8,1)]
    a=np.column_stack([s,v,v-s,s-s.mean(axis=1,keepdims=True),r])
    w=np.lib.stride_tricks.sliding_window_view(a,12,axis=0)
    return np.column_stack([w.mean(2),w.std(2),w[:,:32].max(2),w[:,:32].reshape(len(w),32,3,4).mean(3).reshape(len(w),-1)])

def prepare():
    data=[]; seen=set(); manifest=[]
    for f in sorted(root.glob('*.json')):
        doc=json.loads(f.read_text())
        if doc['state']!='confirmed':continue
        samples=[]; times=[]; prev=None
        for line in (root/doc['stream']).open():
            a=json.loads(line); seq=a['sequence']
            if prev is not None:assert prev+1==seq
            prev=seq
            samples.extend(a['samples']);times.append(a['band_timestamp_us'])
        n=len(samples)//256
        X=features(np.array(samples[:n*256]))
        t=(np.array(times)[15::16][11:]+16*1e6/2048)/1e6
        rnd=doc['round_number']; events=[];valid=np.ones(len(t),bool);daily=np.zeros(len(t),bool)
        cues=[c for c in doc['cues'] if c['confirmed']]
        offset=np.median([c['timing']['clock_offset_us'] for c in cues])
        for c in doc['cues']:
            if not c['confirmed']:
                valid &= (t<c['start_ms']/1000-offset/1e6)|(t>c['end_ms']/1000-offset/1e6+1.5)
                continue
            at=c['timing']['first_sample_band_us']/1e6
            k=names.index(c['id'])
            assert (rnd,k) not in seen
            seen.add((rnd,k))
            if k==13:daily|=(t>=at+1.5)&(t<=at+15)
            else:events.append((at+.8,k))
        data.append((rnd,f.stem,X,t,events,valid,daily))
        manifest.append(dict(round=rnd,session=doc['capture_session'],file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),events=events))
    assert len(seen)==280
    Path('manifest.json').write_text(json.dumps(manifest,indent=2))
    return data

def windows(data):
    xx=[];yy=[]
    for rnd,key,X,t,events,valid,daily in data:
        neg=valid.copy()
        for at,k in events:
            ids=np.flatnonzero(valid&(t>=at+.83)&(t<at+1.81))
            xx.extend(X[ids]);yy.extend([k]*len(ids))
            neg&=(t<at)|(t>at+3.45)
        for i in np.flatnonzero(neg)[::4]:
            xx.append(X[i]);yy.append(13)
    return np.array(xx),np.array(yy)

def fit(data):
    x,y=windows(data)
    print('train',len(x),np.bincount(y),flush=True)
    return [make_pipeline(StandardScaler(), LogisticRegression(C=.018,class_weight='balanced',max_iter=600)).fit(x,y),
        ExtraTreesClassifier(n_estimators=240,max_features='sqrt',random_state=42,n_jobs=4,class_weight='balanced').fit(x,y)]

def predict(models,data):
    x=np.vstack([d[2] for d in data])
    P=sum(m.predict_proba(x) for m in models)/len(models)
    return [(d,p) for d,p in zip(data,np.split(P,np.cumsum([len(d[2]) for d in data])[:-1]))]

def score(pred,threshold,export=None):
    true=[];pp=[];cm=np.zeros((14,14),int);sec=0;daily_sec=0;daily_fp=0;out=[];times=[]
    for (rnd,key,X,t,events,valid,daily),p in pred:
        used=set();sec+=valid.sum()/8;daily_sec+=(daily&valid).sum()/8
        for at,k in events:
            i=np.argmin(abs(t-(at+1.59)))
            assert valid[i]
            true.append(k);pp.append(p[i,:13])
        block=-1e9;prev=-1
        for i in range(len(t)):
            if not valid[i]:prev=-1;continue
            k=int(p[i].argmax())
            if k==13 or p[i,k]<threshold:prev=-1;continue
            stable=prev==k;prev=k
            if not stable or t[i]<block:continue
            block=t[i]+1.7
            match=next((j for j,(at,label) in enumerate(events) if j not in used and .0<=t[i]-at<=2.125),None)
            if match is None:
                cm[13,k]+=1;daily_fp+=int(daily[i])
            else:
                used.add(match);at,label=events[match];cm[label,k]+=1
                if k==label:times.append(t[i]-at)
            out.append((rnd,key,float(t[i]),names[k],float(p[i,k]),match))
        for j,(_,label) in enumerate(events):
            if j not in used:cm[label,13]+=1
    tp=int(cm.trace());fp=int(cm[:,:13].sum()-tp);fn=len(true)-tp
    if export:
        np.savez_compressed(export+'.npz',**{d[1]:np.column_stack([d[3],d[5],d[6],p]) for d,p in pred})
        Path(export+'-events.json').write_text(json.dumps(out))
    y=np.array(true);P=np.array(pp);pr=P.argmax(1);ap=average_precision_score(np.eye(13)[y],P,average=None)
    return dict(threshold=threshold,events=len(y),clip_accuracy=float(np.mean(y==pr)),clip_mAP=float(ap.mean()),
        clip_f1=f1_score(y,pr,average='macro'),clip_cm=confusion_matrix(y,pr,labels=range(13)).tolist(),clip_AP=ap.tolist(),
        TP=tp,FP=fp,FN=fn,F1=2*tp/(2*tp+fp+fn),precision=tp/max(tp+fp,1),recall=tp/len(y),
        stream_cm=cm.tolist(),seconds=sec,FP_hour=3600*fp/sec,everyday_FP=daily_fp,everyday_seconds=daily_sec,
        cue_delay_median_s=float(np.median(times)) if times else None)

if __name__=='__main__':
    data=prepare()
    train=[d for d in data if d[0]<=12];val=[d for d in data if 13<=d[0]<=16];test=[d for d in data if d[0]>16]
    models=fit(train);vp=predict(models,val)
    curve=[score(vp,i/100) for i in range(20,81,5)]
    threshold=max(curve,key=lambda r:(r['F1'],-r['FP']))['threshold']
    print('validation',[(r['threshold'],round(r['F1'],3)) for r in curve])
    joblib.dump((models,threshold,names),'benchmark.joblib',compress=2)
    pred=predict(models,test)
    report=dict(classes=names,validation=curve,test=score(pred,threshold,'test'),new_session=score([p for p in pred if p[0][0]==20],threshold))
    for k in ['test','new_session']:
        print(k,{a:b for a,b in report[k].items() if not isinstance(b,list)})
        print(np.array(report[k]['stream_cm']))
    Path('metrics.json').write_text(json.dumps(report,indent=2,default=float))
    joblib.dump((fit(data),threshold,names),'personal-20.joblib',compress=2)
    print('saved')
