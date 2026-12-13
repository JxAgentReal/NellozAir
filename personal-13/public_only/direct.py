"""Specialized heads for different sensors and label collections, public files only."""
from epn import *
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score
from threadpoolctl import threadpool_limits
import joblib,sys
limits=threadpool_limits(limits=2)
def load(name):
    folder=here/os.environ.get('EPN_DIR','epn') if name=='epn' else cache/'emg-features'
    paths=sorted(folder.glob('*.npz' if name=='epn' else name+'-*.npz'))
    l=[];files=[]
    for p in paths:
        with np.load(p) as f:
            x=f['x'].astype('f');y=f['y'].astype('i4')
            if name=='epn':
                person=p.stem;hold=person.startswith('testing')
            else:
                person=name+'-'+str(int(f['subject']));hold=int(f['subject'])%5==0
                x=np.c_[x.reshape(len(x),-1),x.mean(1).reshape(len(x),-1),x.std(1).reshape(len(x),-1),x.mean(3).reshape(len(x),-1)]
                if name=='meta':y-=4
                if name=='ozdemir':y[y==3]=2
            assert np.isfinite(x).all()
            i=len(files)
            files.append(dict(file=p.name,sha=hashlib.sha256(p.read_bytes()).hexdigest(),user=person,holdout=bool(hold),n=len(y)))
            l.append((x,y,np.full(len(y),i,'i4')))
    a,b,c=map(np.concatenate,zip(*l))
    return a,b,c,files
def train(name):
    x,y,fidx,files=load(name)
    classes={'epn':labels,'meta':['index_press','index_release','middle_press','middle_release','thumb_in','thumb_out','thumb_up','thumb_down','thumb_click'],'grab':['rest','closed','open','other'],'ozdemir':['rest','grip','other']}[name]
    n=len(classes)
    hold=np.array([v['holdout'] for v in files])[fidx]
    key,uid=np.unique([v['user'] for v in files],return_inverse=True)
    u=uid[fidx];assert not set(u[hold])&set(u[~hold])
    def fit(ix):
        rng=np.random.default_rng(945)
        scaler=StandardScaler().fit(x[ix])
        m=MLPClassifier(hidden_layer_sizes=(96,48),batch_size=512,random_state=945,learning_rate_init=.003,alpha=.003)
        # equal total mass per user, equal class mass within a user
        z=u[ix]*n+y[ix]
        counts=np.bincount(z,minlength=len(key)*n)
        mass=1./counts[z]/(counts.reshape(-1,n)>0).sum(1)[u[ix]]
        mass/=mass.mean()
        xx=scaler.transform(x[ix]);yy=y[ix]
        for epoch in range(10 if name!='meta' else 6):
            order=rng.permutation(len(ix))
            for split in np.array_split(order,max(1,len(ix)//16384)):
                m.partial_fit(xx[split],yy[split],classes=np.arange(n),sample_weight=mass[split])
        return (scaler,m)
    report=dict(head=name,classes=classes,people=len(key),test_people=int(len(set(u[hold]))),examples=len(y),test_examples=int(hold.sum()),counts=np.bincount(y).tolist(),unit='labeled trial' if name=='epn' else 'presegmented window',files=files)
    def score(sub):
        st,m=fit(sub)
        test=m.predict_proba(st.transform(x[hold]))
        pred=test.argmax(1);true=y[hold]
        acc=[float(np.mean(pred[u[hold]==idx]==true[u[hold]==idx])) for idx in np.unique(u[hold])]
        return dict(train_people=len(set(u[sub])),train_n=len(sub),accuracy=accuracy_score(true,pred),user_accuracy=float(np.mean(acc)),macro_F1=f1_score(true,pred,average='macro'),class_F1=f1_score(true,pred,average=None).tolist(),confusion=confusion_matrix(true,pred).tolist()),test
    if name=='epn':
        train=np.unique(u[~hold]);rng=np.random.default_rng(11);rng.shuffle(train)
        # Matched number of trials per class. 51*48 trials versus 306*8.
        for tag,people,per in [('few_people',train[:51],48),('more_people',train,8)]:
            indices=[]
            for j in people:
                ids=np.flatnonzero(u==j)
                for k in range(n):
                    pool=ids[y[ids]==k]
                    indices.extend(rng.choice(pool,per,replace=False))
            report[tag],_=score(np.array(indices))
            print(name,tag,report[tag]['accuracy'],flush=True)
    report['test'],pr=score(np.flatnonzero(~hold))
    print(name,len(key),len(y),report['test']['accuracy'],report['test']['macro_F1'],flush=True)
    if name=='epn':name=os.environ.get('EPN_DIR','epn')
    np.savez_compressed(here/(name+'-test.npz'),prob=pr,truth=y[hold],file_index=fidx[hold],user=u[hold])
    frozen=fit(np.arange(len(y)))
    joblib.dump(dict(scaler=frozen[0],model=frozen[1],classes=classes,people=key.tolist()),here/(name+'.joblib'))
    (here/(name+'.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    for name in sys.argv[1:] or ['epn','grab','ozdemir','meta']:train(name)
