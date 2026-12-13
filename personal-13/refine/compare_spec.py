from banks import *
from detector import Detector
src=Path('select_model.py').read_text()
exec(src[src.index('def assess'):src.index('base=')].replace('confidence>=threshold','confidence>=threshold[k]').replace('block=-np.inf','last=-1;end=-1;block=-np.inf').replace('if t[i]<block:continue','''if t[i]<block:continue
            if last==k[i] and not (k[end+1:i]!=last).any():continue
            last=k[i];end=i''').replace('threshold=threshold','threshold=threshold.tolist()'))
def combine(a,b):
    return {k:np.concatenate([a[k][:,:2],b[k]],axis=1) for k in a}
def load(i):
    return combine(dict(np.load('cv%d.npz'%i if i<3 else 'confirm.npz')),dict(np.load('spec%d.npz'%i)))
p={k:v for i in range(3) for k,v in load(i).items()}
cv=[d for d in dev if d[0]<22]
g=np.array(Detector().params['threshold'])
w0=[1,1,0,0,0,0]
ref=assess(cv,p,w0,g,1.1)
weights=[[0,0,1,0,0,0],[0,0,0,1,0,0],[0,0,0,0,1,1],[1,1,1,1,0,0],[1,1,0,0,1,1],[1,1,0,0,1,0],[1,1,1,0,0,0],[1,1,0,1,0,0],[1,0,0,0,1,1],[1,1,1,1,1,1],[1,0,0,0,0,1]]
rows=[]
for w in weights:
    for a in [-.10,-.05,0,.05,.10,.15]:
        for f in [.7,1.1]:
            rows.append(assess(cv,p,w,g+a,f))
Path('spec_search.json').write_text(json.dumps(rows))
ok=[r for r in rows if r['FP']<=ref['FP'] and r['dailyFP']<=ref['dailyFP'] and r['median_ms']<=ref['median_ms']+30]
best=max(ok or rows,key=lambda r:(r['F1'],-r['FP']))
print('eligible',len(ok))
for w in weights:print(w,round(max(r['F1'] for r in rows if r['w']==w),4))
cfg=best['w'],np.array(best['threshold']),best['fast']
Path('spec_config.json').write_text(json.dumps(best))
scores={'cv_old':ref,'cv_new':best}
ms=joblib.load('bank.joblib')
orig=Detector().params['models']
for name,ds,pred in [('comparison',[d for d in dev if d[0]>=22],load(3)),('historical',test,combine(predict(orig,test),bank(ms,test)))]:
    scores[name+'old']=assess(ds,pred,w0,g,1.1)
    scores[name+'new']=assess(ds,pred,*cfg,export=name+'-spec')
for key,val in scores.items():show(key,val)
Path('spec_report.json').write_text(json.dumps(scores,indent=2))
bundle=[(s,m,w) for (s,m),w in zip([(slice(520,None),m) for m in orig]+ms,cfg[0]) if w]
joblib.dump(dict(bundle=bundle,threshold=cfg[1],fast=cfg[2],classes=b.names,cooldown_s=1.7,release=True),'spectral.joblib',compress=2)
