from fit import *
from fusion import mix,logits
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score
names=json.load(open('../round60/results.json'))['classes']
def tune(p,q,y):
    idx=y>=0
    z=y[idx];u=p[idx];v=q[idx]
    def loss(par):
        prob=mix(u,v,par)
        return -np.log(prob[np.arange(len(z)),z]).mean()+.0005*sum(t*t for t in par)
    return minimize(loss,[1,.25,.5],method='L-BFGS-B',bounds=[(.25,3),(0,2),(-2,4)]).x.tolist()
def stats(prob,y):
    p=prob[y>=0];z=y[y>=0]
    pred=p.argmax(1)
    nll=-np.log(p[np.arange(len(z)),z]).mean()
    top=p.max(1);hit=pred==z
    ece=sum(abs((top[ids]-hit[ids]).sum()) for ids in [np.minimum(9,(top*10).astype(int))==j for j in range(10)])/len(z)
    per={}
    for j,k in enumerate(names):
        ids=z==j
        per[k]=dict(n=int(ids.sum()),recall=hit[ids].mean(),mean_probability=p[ids,j].mean(),
                 AP=average_precision_score(ids,p[:,j]),false_argmax=int(((pred==j)&~ids).sum()))
    return dict(n=len(z),log_loss=nll,perplexity=np.exp(nll),accuracy=hit.mean(),macro_recall=np.mean([v['recall'] for v in per.values()]),
                macro_AP=np.mean([per[k]['AP'] for k in names[:13]]),brier=np.square(p-np.eye(14)[z]).sum(1).mean(),
                ECE10=ece,classes=per)
def test_events(ds,prob,j,threshold,steps=3):
    off=0
    tp=fp=fn=neg=0
    delays=[];log=[]
    for _,k,x,t,e,v,d in ds:
        a=prob[off:off+len(t)]
        off+=len(t)
        scores=a[:,j]
        active=(scores>=threshold)&(a.argmax(1)==j)&v
        good=np.flatnonzero(np.convolve(active.astype(int),np.ones(steps,int),'valid')==steps)+steps-1
        gold=[s for s,c in e if c==j]
        last=-np.inf
        for i in good:
            if t[i]-last<2.5:continue
            last=t[i]
            match=next((s for s in gold if 0<=last-s<=2.125),None)
            if match is None:
                fp+=1
                if d[i]:neg+=1
            else:
                tp+=1;gold.remove(match);delays.append(last-match)
            log.append((k,float(last),match is not None))
        fn+=len(gold)
    return dict(TP=tp,FP=fp,FN=fn,daily_FP=neg,F1=2*tp/(2*tp+fp+fn),median_cue_s=float(np.median(delays)) if delays else None,log=log)
def show(k,s):
    print(k,'PPL acc macroR mAP ECE gripAP openAP',*[round(a,4) for a in [s['perplexity'],s['accuracy'],s['macro_recall'],s['macro_AP'],s['ECE10'],s['classes']['grip']['AP'],s['classes']['spread']['AP']]])
if __name__=='__main__':
    data=np.load('A.npz');p=data['base'];y=data['y']
    results={}
    for k in ['raw']+[t for t in data.files if t!='y']:
        q=data['base' if k=='raw' else k]
        par=[1,0,0] if k=='raw' else tune(p,q,y)
        prob=mix(p,q,par) if k!='raw' else p
        s=stats(prob,y)
        show(k,s)
        print(np.round(par,3))
        results[k]=dict(metrics=s,params=par,events={names[j]:{str(th):test_events(A,prob,j,th) for th in [.12,.2,.3,.4,.5,.6,.7]} for j in (2,3)})
    Path('validation.json').write_text(json.dumps(results,indent=2))
