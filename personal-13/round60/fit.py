import os,sys,json,hashlib,time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,'../refine')
from hybrid_detector import HybridDetector,np,joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
exec('def transitional(train):'+Path('../experiments/transitions.py').read_text().split('def transitional(train):')[1].split('for fold in')[0])
old,legacy=joblib.load('../refine/data.joblib')
det=HybridDetector()
names=det.params['classes']
gest=joblib.load('gestures.joblib')
daily=joblib.load('daily.joblib')
manifest=json.load(open('manifest.json'))
assert manifest['segments']==40
assert not {m['session'] for m in manifest['files']}.intersection(m['session'] for m in json.load(open('../update28/manifest.json')))
A=[d for d in gest+daily if d[0]<=55]
B=[d for d in gest+daily if d[0]>55]
assert [sum(len(d[4]) for d in ds) for ds in [old,A,B,legacy]]==[350,455,65,13]
def train(ds,tag):
    x,y=transitional(ds)
    print(tag,x.shape,np.bincount(y))
    models=[make_pipeline(StandardScaler(),LogisticRegression(alpha=1/.018,class_weight='balanced',max_iter=600)).fit(x,y),
        ExtraTreesClassifier(n_estimators=240,max_features='sqrt',random_state=42,n_jobs=4,class_weight='balanced').fit(x,y)]
    obj=dict(det.params,models=models,hybrid=det.config,fast=1.1)
    path=Path(tag+'.joblib')
    joblib.dump(obj,path,compress=2)
    result['models'][tag]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),events=sum(len(d[4]) for d in ds),windows=len(y))
    Path('results.json').write_text(json.dumps(result,indent=2))
    return joblib.load(path)['models']
def evaluate(ms,ds,tag):
    mat=np.zeros((14,14),int)
    times=[];hits=[];secs=neg=0;bad=0;streams={}
    x=np.vstack([d[2] for d in ds])
    probs=np.mean([m.predict_proba(x) for m in ms],axis=0)
    for (r,key,x,t,events,valid,rest),p in zip(ds,np.split(probs,np.cumsum([len(d[2]) for d in ds])[:-1])):
        det.reset();used=set()
        streams[key]=np.c_[t,valid,rest,p]
        secs+=int(valid.sum())/8;neg+=int((rest&valid).sum())/8
        for tt,q,ok,day in zip(t,p,valid,rest):
            name=det.decide(q,tt)
            if not name or not ok:continue
            k=names.index(name)
            j=next((i for i,(a,label) in enumerate(events) if i not in used and 0<=tt-a<=2.125),None)
            actual=13
            if j is not None:
                used.add(j);at,actual=events[j]
                if k==actual:times.append(float(tt-at)*1000)
            elif day:bad+=1
            mat[actual,k]+=1
            hits.append([key,float(tt),actual,k,float(q[k])])
        for i,(a,label) in enumerate(events):
            if i not in used:mat[label,13]+=1
    tp=int(mat.trace());fp=int(mat[:,:13].sum()-tp);fn=int(mat[:13].sum()-tp)
    score=dict(TP=tp,FP=fp,FN=fn,F1=2*tp/(2*tp+fp+fn),precision=tp/(tp+fp),recall=tp/(tp+fn),seconds=secs,daily_seconds=neg,daily_FP=bad,
               cue_ms=np.percentile(times,[50,95]).tolist(),matrix=mat.tolist())
    result['scores'][tag]=score
    print(tag, {k:v for k,v in score.items() if k!='matrix'},mat.diagonal())
    np.savez_compressed(tag+'.npz',**streams)
    Path(tag+'-events.json').write_text(json.dumps(hits))
    Path('results.json').write_text(json.dumps(result,indent=2))
result=dict(classes=names,models={},scores={},protocol='Frozen hybrid. 125 ms stride. First event 0 to 2125 ms after cue. 1.7 s cooldown. A rounds 21-55. B rounds 56-60. Legacy previously inspected.')
evaluate(det.params['models'],A,'old_A')
evaluate(det.params['models'],B,'old_B')
a=train(old+A,'plus35')
evaluate(a,B,'plus35_B')
full=train(old+A+B,'personal-67')
evaluate(full,legacy,'historical')
rev=train(old+B,'plus5')
evaluate(rev,A,'plus5_A')
