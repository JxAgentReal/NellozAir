from learn import *
weights=[[1,1,0,0],[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,1,1],[0,1,1,1],[0,1,0,2],[0,1,2,0],[1,0,1,1]]
def assess(ds,p,w,threshold,fast,export=None):
    cm=np.zeros((14,14),int); delays=[];dailyfp=0;events=[];seconds=0
    for rnd,key,x,t,truth,valid,daily in ds:
        q=np.average(p[key],axis=1,weights=w)
        k=q.argmax(1); confidence=q.max(1)
        good=(confidence>=threshold)&(k!=13)
        pair=np.r_[False,good[1:]&good[:-1]&(k[:-1]==k[1:])]
        # Produce actions before looking at annotations or excluded intervals.
        block=-np.inf;used=set();seconds+=valid.sum()/8
        for i in np.flatnonzero(pair|(good&(confidence>=fast))):
            if t[i]<block:continue
            block=t[i]+1.7
            if not valid[i]:continue
            j=next((j for j,(at,label) in enumerate(truth) if j not in used and 0<=t[i]-at<=2.125),None)
            label=13
            if j is not None:
                used.add(j);at,label=truth[j]
                if label==k[i]: delays.append(float(t[i]-at))
            elif daily[i]:dailyfp+=1
            cm[label,k[i]]+=1
            events.append([rnd,key,float(t[i]),int(k[i]),label,float(confidence[i])])
        for j,(_,label) in enumerate(truth):
            if j not in used:cm[label,13]+=1
    tp=int(cm.trace()); fp=int(cm[:,:13].sum()-tp);fn=int(cm[:13].sum()-tp)
    if export: Path(export+'.json').write_text(json.dumps(events))
    return dict(w=w,threshold=threshold,fast=fast,TP=tp,FP=fp,FN=fn,F1=2*tp/(2*tp+fp+fn),dailyFP=dailyfp,seconds=seconds,cm=cm.tolist(),median_ms=float(np.median(delays)*1000),p95_ms=float(np.percentile(delays,95)*1000))
def show(label,r):print(label,{k:v for k,v in r.items() if k!='cm'},np.diag(r['cm']))
base=([1,1,0,0],.55,1.1)
cv=[d for d in dev if d[0]<22]
p={k:v for i in range(3) for k,v in np.load('cv%d.npz'%i).items()}
ref=assess(cv,p,*base)
allrows=[assess(cv,p,w,a/100,h) for w in weights for a in range(30,76,5) for h in [1.1,.75,.6] if h>a/100]
eligible=[r for r in allrows if r['FP']<=ref['FP'] and r['median_ms']<=ref['median_ms'] and r['dailyFP']<=ref['dailyFP']]
best=max(eligible,key=lambda r:(r['F1'],-r['median_ms'],-r['FP']))
cfg=best['w'],best['threshold'],best['fast']
Path('search.json').write_text(json.dumps(allrows))
Path('chosen.json').write_text(json.dumps(cfg))
scores={'cv_old':ref,'cv_new':best}
for name,ds,pred in [('comparison',[d for d in dev if d[0]>=22],dict(np.load('confirm.npz'))),('historical',test,predict(joblib.load('models.joblib'),test))]:
    for label,params in [('old',base),('new',cfg)]:
        scores[name+label]=assess(ds,pred,*params,export=name+label)
for key,val in scores.items():show(key,val)
Path('report.json').write_text(json.dumps(scores,indent=2))
models=joblib.load('models.joblib')
joblib.dump(dict(models=[m for m,w in zip(models,cfg[0]) if w],weights=[w for w in cfg[0] if w],threshold=cfg[1],fast=cfg[2],classes=b.names,cooldown_s=1.7),'candidate.joblib',compress=2)
