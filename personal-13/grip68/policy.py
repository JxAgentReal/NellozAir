from simulate import *
def build_aux(p,q,t,config):
    cal=mix(p,q,config['temperature'])
    return np.c_[cal[:,2:4],t[:,1:3],p[:,2:4]]
def make_aux():
    a=np.load('A.npz')
    return build_aux(a['base'],a['lda1'],np.load('shortA.npz')['tree01'],json.load(open('stack.json')))
def measures(ds,aux,j):
    transfers=joblib.load('transfer.joblib')
    off=0;out=[]
    for _,k,x,t,e,v,d in ds:
        rows=aux[off:off+len(x),j-2::2]
        off+=len(x)
        expected='fist' if j==2 else 'open'
        frames=transfers[k]
        ix=np.searchsorted([a[0] for a in frames],np.arange(len(t))*16+195,side='right')
        ev=np.r_[0,np.cumsum([a[1]==expected for a in frames])]
        votes=ev[ix]-ev[np.maximum(ix-7,0)]
        out.append(np.c_[rows,votes])
    return np.vstack(out)
def classify(features,j):
    cal,tree,raw,votes=features.T
    return (tree*.70+np.sqrt(cal)*.15+raw*.15+.015*np.minimum(4,votes)).clip(0,1)
if __name__=='__main__':
    aux=make_aux()
    for j in (2,3):
        data=measures(A,aux,j)
        vals=classify(data,j)
        print(names[j])
        for steps in (2,3,4,5):
            out=[]
            for th in [.12,.16,.20,.24,.28,.32,.36,.4,.44,.48,.52]:
                q=np.zeros((len(vals),14))
                q[:,j]=vals
                ev=test_events(A,q,j,th,steps)
                out.append((th,ev['TP'],ev['FP'],ev['daily_FP']))
            print(steps,out)
