from pathlib import Path
src=Path('compare_spec.py').read_text()
exec(src[:src.index('weights=')])
# Smooth causal probabilities and require a margin over runner-up.
def filtered(p,w,alpha):
    out={}
    for key,v in p.items():
        q=np.average(v,axis=1,weights=w)
        for i in range(1,len(q)):q[i]+=alpha*(q[i-1]-q[i])
        out[key]=q[:,None,:]
    return out
rows=[]
for w in [w0,[1,1,1,1,0,0],[1,1,0,0,1,1],[1,1,1,0,0,0]]:
    for alpha in [.25,.45,.6]:
        pp=filtered(p,w,alpha)
        for sub in [.0,.025,.05,.075,.1,.125,.15]:
            for fast in [.45,.5,.55,.6,.7,1.1]:
                r=assess(cv,pp,[1],g-sub,fast)
                r.update(alpha=alpha,weights=w)
                rows.append(r)
Path('evidence_search.json').write_text(json.dumps(rows))
ok=[r for r in rows if r['FP']<=ref['FP'] and r['dailyFP']<=ref['dailyFP'] and r['median_ms']<=ref['median_ms']+30]
best=max(ok,key=lambda r:(r['F1'],-r['FP']))
scores={'cv_old':ref,'cv_new':best}
ms=joblib.load('bank.joblib')
orig=Detector().params['models']
for name,ds,pred in [('comparison',[d for d in dev if d[0]>=22],load(3)),('historical',test,combine(predict(orig,test),bank(ms,test)))]:
    scores[name+'old']=assess(ds,pred,w0,g,1.1)
    scores[name+'new']=assess(ds,filtered(pred,best['weights'],best['alpha']),[1],np.array(best['threshold']),best['fast'],export=name+'-smooth')
for key,v in scores.items():print(key,round(v['F1'],4),v['TP'],v['FP'],v['dailyFP'],round(v['median_ms']),round(v['p95_ms']),np.diag(v['cm']))
show('best',best)
Path('evidence_report.json').write_text(json.dumps(scores,indent=2))
bundle=[(s,m,w) for (s,m),w in zip([(slice(520,None),m) for m in orig]+ms,best['weights']) if w]
joblib.dump(dict(bundle=bundle,alpha=best['alpha'],threshold=np.array(best['threshold']),fast=best['fast'],classes=b.names,cooldown_s=1.7,release=True),'smooth.joblib',compress=2)
