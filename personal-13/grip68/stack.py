from compare import *
from binary import fit3
from scipy.special import expit
def scores(long,fast,tree,j):
    # Evidence for the desired gesture vs strongest competing gesture,
    # including everyday as its own class.
    x=long[:,j]
    f=fast[:,j]
    r=tree[:,j-1]
    return np.c_[logits(x),-logits(1-x),logits(f),-logits(1-f),logits(r),-logits(1-r)]
def train_stack(p,q,t,j,ds):
    y=supervision(ds)
    # During movement transitions (outside the labelled steady state)
    # teach rejection of transitions for the other classes.
    off=0
    for _,k,x,clock,events,valid,_ in ds:
        rows=y[off:off+len(x)]
        for s,c in events:
            if c!=j:rows[valid&(clock>=s)&(clock<=s+2.35)]=c
        off+=len(x)
    z=(y[y>=0]==j).astype(float)
    X=scores(p,q,t,j)[y>=0]
    def loss(w):
        a=X@w[1:]+w[0]
        return (np.logaddexp(0,a)-z*a).sum()+2*(w[1:]**2).sum()
    return minimize(loss,[0,1,1,0,0,1,1],bounds=[(-10,10)]+[(0,4)]*6,method='L-BFGS-B').x.tolist()
def combine(p,q,t,w,j):
    return expit(scores(p,q,t,j)@w[1:]+w[0])
def gate(ds,s,j,th,step):
    fake=np.zeros((len(s),14))
    fake[:,j]=s
    return test_events(ds,fake,j,th,step)
if __name__=='__main__':
    a=np.load('A.npz')
    t=np.load('shortA.npz')['tree01']
    config=dict(temperature=json.load(open('validation.json'))['lda1']['params'])
    for j in (2,3):
        p,q=a['base'],a['lda1']
        w=train_stack(p,q,t,j,A)
        s=combine(p,q,t,w,j)
        print(names[j],np.round(w,3))
        print('AP',average_precision_score(a['y'][a['y']>=0]==j,s[a['y']>=0]))
        config[names[j]]=w
        for step in (2,3,4):
            print(step,*[(th,ev['TP'],ev['FP'],ev['daily_FP']) for th in [.08,.12,.20,.30,.40,.50,.60,.70] for ev in [gate(A,s,j,th,step)]])
    Path('stack.json').write_text(json.dumps(config,indent=2))
