import os,sys,json
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,'..')
import train as b
from train import np,joblib,Path,make_pipeline,StandardScaler,LogisticRegression
from sklearn.preprocessing import Normalizer
from sklearn.kernel_approximation import Nystroem
from sklearn import config_context
exp=Path('../experiments')
exec('def logistic():'+ (exp/'models.py').read_text().split('def logistic():')[1].split('for fold in')[0])
exec('def transitional(train):'+(exp/'transitions.py').read_text().split('def transitional(train):')[1].split('for fold in')[0])
dev,test=joblib.load('data.joblib')
def learn(ds):
    x,y=transitional(ds)
    lr,tree=fit(x,y)
    norm=make_pipeline(StandardScaler(),Normalizer(),LogisticRegression(alpha=.08,class_weight='balanced',max_iter=400)).fit(x,y)
    kernel=make_pipeline(StandardScaler(),Normalizer(),Nystroem(gamma=.85,n_components=512,random_state=42),LogisticRegression(alpha=.04,class_weight='balanced',max_iter=400)).fit(x,y)
    return [lr,tree,norm,kernel]
def predict(ms,ds):
    x=np.vstack([d[2] for d in ds])
    probs=np.stack([m.predict_proba(x) for m in ms],axis=1)
    return dict(zip([d[1] for d in ds],np.split(probs,np.cumsum([len(d[2]) for d in ds])[:-1])))
if __name__=='__main__':
    for i,interval in enumerate([(1,7),(8,14),(15,21)]):
        tr=[d for d in dev if d[0]<22 and not interval[0]<=d[0]<=interval[1]]
        va=[d for d in dev if interval[0]<=d[0]<=interval[1]]
        np.savez('cv%d.npz'%i,**predict(learn(tr),va))
        print('fold',i)
    ms=learn([d for d in dev if d[0]<22])
    np.savez('confirm.npz',**predict(ms,[d for d in dev if d[0]>=22]))
    print('comparison ready')
    joblib.dump(learn(dev),'models.joblib',compress=2)
    print('full fit ready')
