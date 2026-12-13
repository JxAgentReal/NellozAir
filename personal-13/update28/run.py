import os,sys,hashlib,json
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.chdir(Path(__file__).resolve().parent)
exp=Path('../experiments')
exec((exp/'prepare.py').read_text().split('data=b.prepare()')[0])
exec('def logistic():'+ (exp/'models.py').read_text().split('def logistic():')[1].split('for fold in')[0])
exec('def transitional(train):'+(exp/'transitions.py').read_text().split('def transitional(train):')[1].split('for fold in')[0])
old=joblib.load(exp/'features.joblib')
manifest=json.loads((exp/'manifest.json').read_text())
for m in manifest:
    assert hashlib.sha256((b.root/m['file']).read_bytes()).hexdigest()==m['sha256']
assert {m['file'][:-5] for m in manifest}=={d[1] for d in old}
b.root=b.root.parent/'check'
src=Path('../train.py').read_text().split('def prepare():')[1].split('def windows')[0]
exec('def prepare():'+src.replace('len(seen)==280','seen=={(r,k) for r in range(1,9) for k in range(14)}-{(8,5)}').replace('manifest.json','check_manifest.json'),b.__dict__)
new=[(r+20,*d) for r,*d in b.prepare()]
old_sessions={a['session'] for a in manifest}
for m in json.loads(Path('check_manifest.json').read_text()):
    assert m['session'] not in old_sessions
    m['round']+=20
    manifest.append(m)
assert len({d[1] for d in old+new})==len(old+new)
Path('manifest.json').write_text(json.dumps(manifest,indent=2))
data=[(r,k,x[:,248:],*a) for r,k,x,*a in old+new]
report={'names':b.names,'models':{},'scores':{}}
def evaluate(label,models,ds):
    s=b.score(b.predict(models,ds),.55,label)
    report['scores'][label]=s
    print(label,s['events'],s['TP'],s['FP'],s['FN'],round(s['F1'],4),np.diag(s['stream_cm']),s['everyday_FP'])
def train(label,lo,hi,save=False):
    subset=[d for d in data if lo<=d[0]<=hi and d[1] not in held]
    x,y=transitional(subset)
    ms=fit(x,y)
    info=dict(first=lo,last=hi,events=sum(len(d[4]) for d in subset),windows=len(y))
    if save:
        path=Path(label+'.joblib')
        joblib.dump((ms,.55,b.names),path,compress=2)
        info['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        ms,gate,order=joblib.load(path)
        assert gate==.55 and order==b.names
        assert all(np.isclose(m.predict_proba(x[:1]).sum(),1) for m in ms)
    report['models'][label]=info
    print(label,info)
    return ms
prior,gate,order=joblib.load(exp/'personal-transitions.joblib')
assert gate==.55 and order==b.names
test=[d for d in data if d[0]==28 or (d[0]==27 and [k for at,k in d[4]]==[5])]
held={d[1] for d in test}
assert sorted(k for d in test for at,k in d[4])==list(range(13))
report['held_out']=sorted(held)
evaluate('prior',prior,test)
evaluate('combined',train('personal-27',1,27,True),test)
Path('report.json').write_text(json.dumps(report,indent=2,default=float))
