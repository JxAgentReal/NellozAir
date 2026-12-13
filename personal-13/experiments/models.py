import sys
sys.path.insert(0,'..')
import train as b
from train import np,joblib,json
data=joblib.load('features.joblib')
groups={'fist':[2,3,9,11,13],'fingers':[1,0,4,5,6,7,8,13],'wave':[11,12,3,2,13]}
def logistic():
    return b.make_pipeline(b.StandardScaler(),b.LogisticRegression(alpha=1/.018,class_weight='balanced',max_iter=600))
def fit(x,y):
    return [logistic().fit(x,y),b.ExtraTreesClassifier(n_estimators=240,max_features='sqrt',random_state=42,n_jobs=4,class_weight='balanced').fit(x,y)]
for fold in [4,0,1,2,3]:
    val=(fold+4)%5
    tr=[d for d in data if (d[0]-1)//4 not in (fold,val)]
    ev=[d for d in data if (d[0]-1)//4 in (fold,val)]
    x,y=b.windows(tr); z=np.vstack([d[2] for d in ev])
    scores={}
    for name,sl in [('baseline',slice(0,248)),('robust',slice(248,496)),('temporal',slice(248,None))]:
        ms=fit(x[:,sl],y)
        scores[name]=sum(m.predict_proba(z[:,sl]) for m in ms)/2
    scores['fusion']=(scores['baseline']+scores['robust']+scores['temporal'])/3
    combined=scores['fusion'].copy()
    for tag,group in groups.items():
        ids=np.isin(y,group)
        model=logistic().fit(x[ids,248:],y[ids])
        idx=model.classes_
        q=model.predict_proba(z[:,248:])
        def adjust(p):
            out=p.copy()
            out[:,idx]=.4*p[:,idx]+.6*q*p[:,idx].sum(1,keepdims=True)
            return out
        scores[tag]=adjust(scores['fusion'])
        combined=adjust(combined)
    scores['specialists']=combined
    np.savez_compressed('fold%d.npz'%fold,**scores)
    print('done fold',fold)
