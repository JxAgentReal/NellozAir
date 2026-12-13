import sys
sys.path.insert(0,'..')
import train as b
from train import np,joblib,json,Path
data=joblib.load('features.joblib')
results={};out={}
for fold in range(5):
    val=(fold+4)%5
    ev=[d for d in data if (d[0]-1)//4 in (fold,val)]
    probs=np.load('fold%d.npz'%fold)
    for name in probs.files:
        ps=list(zip(ev,np.split(probs[name],np.cumsum([len(d[2]) for d in ev])[:-1])))
        vp=[p for p in ps if (p[0][0]-1)//4==val]
        tp=[p for p in ps if (p[0][0]-1)//4==fold]
        curve=[b.score(vp,i/100) for i in range(20,81,5)]
        best=max(curve,key=lambda r:(r['F1'],-r['FP']))
        if name=='baseline':budget=best['FP']
        matched=max((r for r in curve if r['FP']<=budget),key=lambda r:(r['recall'],-r['FP']),default=curve[-1])
        for tag,r in [('',best),('_matched',matched)]:
            s=b.score(tp,r['threshold'],(name+'-'+str(fold)) if not tag else None)
            s['val_fp']=r['FP']
            results.setdefault(name+tag,[]).append(s)
        if name=='baseline' and fold==4:
            assert s['stream_cm']==json.load(open('../metrics.json'))['test']['stream_cm']
for name,r in results.items():
    c=np.sum([a['stream_cm'] for a in r],axis=0)
    tp=c.trace();fp=c[:,:13].sum()-tp;fn=260-tp
    assert (c[:13].sum(axis=1)==20).all()
    daily=sum(a['everyday_FP'] for a in r)
    f=2*tp/(2*tp+fp+fn)
    out[name]=dict(TP=int(tp),FP=int(fp),FN=int(fn),F1=f,clip_accuracy=np.mean([a['clip_accuracy'] for a in r]),daily_fp=daily,daily_sec=sum(a['everyday_seconds'] for a in r),seconds=sum(a['seconds'] for a in r),cm=c.tolist(),folds=r)
    print(name,round(f*100,2),tp,fp,fn,daily,'peace fist curl extend',c.diagonal()[[1,2,11,12]],'reversed',c[11,12]+c[12,11],'folds',[round(a['F1']*100) for a in r])
Path('results.json').write_text(json.dumps(out,indent=2,default=float))
