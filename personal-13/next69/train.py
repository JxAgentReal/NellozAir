import os,sys,hashlib,time,json
from pathlib import Path
out=Path(__file__).resolve().parent
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
sys.path[:0]=[str(out.parent/p) for p in ('grip68','frozen67')]
from compare import *
from worker import Frozen,SHA
from memory import assemble
from sklearn.svm import LinearSVC
from sklearn.kernel_approximation import Nystroem
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=1)
def loadnew():
    ds,s=joblib.load(out/'new.joblib')
    feat.update(s)
    return ds
def reps(ds):return [(d[2],feat[d[1]]) for d in ds]
def ids(ds):
    select=[];off=0
    for d in ds:
        y=supervision([d])
        select.extend(off+np.flatnonzero((y>=0)&(y<13)))
        select.extend(off+np.flatnonzero(y==13)[::3])
        off+=len(y)
    return np.array(select)
variants={'norm':'long','spec':'all','no4':'minus4','no45':'minus45','rbf':'long','lda':'short','tree':'all','fisher':'all'}
def train_variant(key,ds):
    if key=='lda':return fit(ds,'lda',True)
    sel=ids(ds);y=supervision(ds)[sel]
    z=assemble(reps(ds),variants[key])[sel]
    if key=='tree':clf=ExtraTreesClassifier(n_estimators=144,n_jobs=4,random_state=69,class_weight='balanced')
    elif key=='fisher':clf=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=np.ones(14)/14)
    else:
        layers=[StandardScaler(),Normalizer()]
        if key=='rbf':layers.append(Nystroem(gamma=1.55,n_components=720,random_state=690))
        clf=make_pipeline(*layers,LogisticRegression(alpha=.08 if key!='rbf' else .035,class_weight='balanced',max_iter=420))
    return clf.fit(z,y)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def predict(m,ds,key):
    return m.predict_proba(assemble(reps(ds),variants[key]))
def trainbase(ds):
    ii=ids(ds);x=np.vstack([d[2] for d in ds])[ii];y=supervision(ds)[ii]
    return [make_pipeline(StandardScaler(),LogisticRegression(alpha=1/.018,class_weight='balanced',max_iter=600)).fit(x,y),
        ExtraTreesClassifier(n_estimators=240,max_features='sqrt',random_state=42,n_jobs=4,class_weight='balanced').fit(x,y)]
def predictbase(ms,ds):
    X=np.vstack([d[2] for d in ds])
    return np.mean([m.predict_proba(X) for m in ms],axis=0)
if __name__=='__main__':
    for stage,tr,query,base in [('A',old,A,'old_A'),('B',old+A,B,'plus35_B')]:
        full={'base':baseline(query,base),'y':supervision(query)}
        show(stage+'_base',stats(full['base'],full['y']))
        for key in variants:
            start=time.time()
            m=train_variant(key,tr)
            full[key]=predict(m,query,key)
            show(stage+'_'+key,stats(full[key],full['y']))
            print('seconds',round(time.time()-start,1),flush=True)
            np.savez_compressed(out/(stage+'.npz'),**full)
