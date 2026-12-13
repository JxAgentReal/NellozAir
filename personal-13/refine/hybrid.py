from pathlib import Path
src=Path('evidence.py').read_text()
exec(src[:src.index('rows=[]')])
# Use original predictions and gates on groups of short gestures.
groups=[[7,8,9],[7,8,9,10],[7,8,9,10,11,12],[0,1,4,5,6,7,8,9,10,11,12]]
def mix(p,group,alpha,w):
    out=filtered(p,w,alpha)
    for k,v in out.items():
        raw=p[k][:,:2].mean(1)
        use=np.isin(raw.argmax(1),group)|np.isin(v[:,0].argmax(1),group)
        v[use,0]=raw[use]
    return out
import inspect
code=Path('select_model.py').read_text().split('def show')[0]
code=code[code.index('def assess'):].replace('confidence>=threshold','confidence>=threshold[k]').replace('confidence>=fast','confidence>=fast[k]').replace('block=-np.inf','last=-1;end=-1;block=-np.inf').replace('if t[i]<block:continue','''if t[i]<block:continue
            if last==k[i] and not (k[end+1:i]!=last).any():continue
            last=k[i];end=i''').replace('threshold=threshold','threshold=threshold.tolist()').replace('fast=fast','fast=fast.tolist()').replace('def assess','def hybrid')
exec(code)
rows=[]
for group in groups:
    for w in [[1,1,0,0,1,1],w0,[1,1,1,1,0,0]]:
        for alpha in [.45,.6]:
            pp=mix(p,group,alpha,w)
            for sub in [.0,.025,.05,.075,.1]:
                for fast in [.45,.55,.65]:
                    a=g-sub;a[group]=g[group]
                    h=np.full(14,fast);h[group]=1.1
                    r=hybrid(cv,pp,[1],a,h)
                    r.update(alpha=alpha,weights=w,group=group)
                    rows.append(r)
Path('hybrid_search.json').write_text(json.dumps(rows))
ok=[r for r in rows if r['FP']<=ref['FP'] and r['dailyFP']<=ref['dailyFP'] and r['median_ms']<=ref['median_ms']+30]
best=max(ok,key=lambda r:(r['F1'],-r['FP']))
scores={'cv_old':ref,'cv_new':best}
ms=joblib.load('bank.joblib')
orig=Detector().params['models']
for name,ds,pred in [('comparison',[d for d in dev if d[0]>=22],load(3)),('historical',test,combine(predict(orig,test),bank(ms,test)))]:
    scores[name+'old']=assess(ds,pred,w0,g,1.1)
    scores[name+'new']=hybrid(ds,mix(pred,best['group'],best['alpha'],best['weights']),[1],np.array(best['threshold']),np.array(best['fast']),export=name+'-hybrid')
for key,v in scores.items():print(key,round(v['F1'],4),v['TP'],v['FP'],v['dailyFP'],round(v['median_ms']),round(v['p95_ms']),np.diag(v['cm']))
show('best',best)
Path('hybrid_report.json').write_text(json.dumps(scores,indent=2))
joblib.dump(dict(bundle=[(slice(520,None),m) for m in orig]+ms,**best,classes=b.names,cooldown_s=1.7,release=True),'hybrid.joblib',compress=2)
