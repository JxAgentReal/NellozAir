from pathlib import Path
src=Path('models.py').read_text()
exec(src[:src.index('for fold in')])
def transitional(train):
    x=[];y=[]
    for rnd,key,X,t,events,valid,daily in train:
        neg=valid.copy()
        for at,k in events:
            ids=np.flatnonzero(valid&(t>=at+.68)&(t<at+1.81))
            x.extend(X[ids]);y.extend([k]*len(ids))
            neg&=(t<at)|(t>at+2.35)
        for i in np.flatnonzero(neg)[::3]:
            x.append(X[i]);y.append(13)
    return np.array(x),np.array(y)
for fold in range(5):
    val=(fold+4)%5
    tr=[d for d in data if (d[0]-1)//4 not in (fold,val)]
    ev=[d for d in data if (d[0]-1)//4 in (fold,val)]
    x,y=transitional(tr); z=np.vstack([d[2] for d in ev])
    scores={}
    for name,sl in [('transition',slice(0,248)),('time2',slice(248,None))]:
        ms=fit(x[:,sl],y)
        scores[name]=sum(m.predict_proba(z[:,sl]) for m in ms)/2
    scores['mix']=(scores['transition']+scores['time2'])/2
    np.savez_compressed('motion%d.npz'%fold,**scores)
    print(fold)
