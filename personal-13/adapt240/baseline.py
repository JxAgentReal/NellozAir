from pathlib import Path
import sys,os,time
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
out=Path(__file__).resolve().parent
sys.path[:0]=[str(out.parent/k) for k in ('focus220','command230')]
from calibrated_stream import CalibratedFocus
from stream import spatial,features,pattern,joblib,np,softmax,json
from rest import features as rest_inputs
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=1)
net=CalibratedFocus()
m=net.model
db=joblib.load(out/'focus.joblib')
db.update(joblib.load(out.parent/'three_stage/cache.joblib'))
specialist=joblib.load(out.parent/'command230/rest-sklearn.joblib')
for clf in [*m['base'],*m['models'].values(),net.gate,net.verifier]:
    if hasattr(clf,'n_jobs'):clf.n_jobs=1
def pack(d):
    x,u=d[2],d[8]
    xf,uf=x.astype('f'),u.astype('f')
    g=net.gate.predict_proba(pattern(xf,uf))[:,1]
    ctx=net.verifier.predict_proba(features(xf,uf))[:,1];ctx[:16]=1
    rest=specialist.predict_proba(rest_inputs(xf,uf))[:,1]
    p={'base':np.mean([clf.predict_proba(x) for clf in m['base']],axis=0),
       'tree':m['models']['tree'].predict_proba(spatial((x,u),'all')),
       'lda':m['models']['lda'].predict_proba(u)}
    z=sum(w*np.log(np.maximum(1e-5,p[k])) for k,w in m['config']['weights'].items())
    z[:,13]+=m['config']['bias']
    base=softmax(z,axis=1)
    q,a,b=map(np.stack,zip(*(net.likelihood(x[max(0,i-16):i+1],u[max(0,i-16):i+1]) for i in range(len(x)))))
    trig=softmax(.65*np.log(np.maximum(base,1e-10))+.35*(.5*a+.5*b),axis=1)
    return dict(base=base,q=q,g=g,ctx=ctx,rest=rest,trig=trig,day=d[6],y=d[9])
split=json.load(open(out/'splits.json'))['pilot']
keys=split['test']+[k for k in db if k in split['train'] and k.split('-')[0] in {v['run'] for v in json.load(open(out/'manifest.json'))['docs']}]
data={}
for i,k in enumerate(keys):
    data[k]=pack(db[k])
    if i%20==0:print(i,k,flush=True)
joblib.dump(data,out/'baseline.joblib')
joblib.dump({k:(db[k][0],k,None,*db[k][3:7]) for k in data},out/'streams.joblib')

