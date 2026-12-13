"""Calibrate on historical session A. Validate on B. Never open rounds 61-65 here."""
from train import *
from scipy.special import softmax
from scipy.optimize import minimize
def logp(p):return np.log(np.maximum(1e-5,p))
def combine(tab,conf):
    score=sum(w*logp(tab[k]) for k,w in conf['weights'].items())
    score[:,13]+=conf['bias']
    return softmax(score,axis=1)
def calibrate(tab,keys):
    sel=tab['y']>=0
    z=tab['y'][sel]
    data=np.stack([logp(tab[k][sel]) for k in keys],axis=-1)
    target=np.eye(14)[z]
    def loss(w):
        s=data@w[:-1]
        s[:,13]+=w[-1]
        pr=softmax(s,axis=1)
        err=(pr-target)/len(z)
        g=np.r_[np.einsum('ij,ijk->k',err,data),err[:,13].sum()]
        return -np.log(pr[np.arange(len(z)),z]).mean()+.002*(w@w),g+.004*w
    w=minimize(loss,[1]+[.08]*(len(keys)-1)+[1.],method='L-BFGS-B',jac=True,bounds=[(.15,3)]+[(0,1.8)]*(len(keys)-1)+[(-2,4)]).x
    return dict(weights={k:float(v) for k,v in zip(keys,w) if v>.001},bias=float(w[-1]))
def replay(ds,prob,det,events=False):
    pos=0;mat=np.zeros((14,14),int)
    neg=bad=0;times=[];log=[]
    for r,key,x,t,e,v,d in ds:
        det.reset();used=set();neg+=int((v&d).sum())
        for s,q,ok,day in zip(t,prob[pos:pos+len(t)],v,d):
            label=det.decide(q,s)
            if not label or not ok:continue
            k=names.index(label)
            j=next((i for i,(a,c) in enumerate(e) if i not in used and 0<=s-a<=2.125),None)
            true=13
            if j is not None:
                used.add(j);a,true=e[j]
                if k==true:times.append((s-a)*1000)
            elif day:bad+=1
            mat[true,k]+=1
            if events:log.append(dict(run=key,round=r,time=s,actual=names[true],predicted=label,score=q[k]))
        for i,(s,c) in enumerate(e):
            if i not in used:
                mat[c,13]+=1
                if events:log.append(dict(run=key,round=r,cue=s,actual=names[c],predicted=None))
        pos+=len(t)
    assert pos==len(prob)
    tp=int(mat.trace());fp=int(mat[:,:13].sum()-tp);fn=int(mat[:13].sum()-tp)
    cls={k:dict(hit=int(mat[j,j]),total=int(mat[j].sum()),FP=int(mat[:,j].sum()-mat[j,j])) for j,k in enumerate(names[:13])}
    return dict(TP=tp,FP=fp,FN=fn,F1=2*tp/(2*tp+fp+fn),precision=tp/max(1,tp+fp),recall=tp/(tp+fn),
        macro_F1=np.mean([2*v['hit']/max(1,v['total']+v['hit']+v['FP']) for v in cls.values()]),
        daily_seconds=neg/8,daily_FP=bad,per_class=cls,cue_to_hit_ms=np.percentile(times,[50,95]).tolist() if times else None,
        confusion=mat.tolist(),events=log)
def test(ds,prob,det,y,log=False):
    r=replay(ds,prob,det,log)
    r['windows']=stats(prob,y)
    return r
def concise(x):
    return [x['TP'],x['FP'],x['FN'],x['daily_FP'],round(x['F1'],4),round(x['windows']['macro_AP'],4),round(x['windows']['perplexity'],3)]
if __name__=='__main__':
    a=dict(np.load(out/'A.npz'));b=dict(np.load(out/'B.npz'))
    det=Frozen()
    for x,ds in [(a,A),(b,B)]:assert np.array_equal(x['y'],supervision(ds))
    families={'cal':[], 'short':['lda'],'spectral':['tree'],'stable':['no4','no45'],'multiscale':['tree','lda'],
        'radial':['tree','rbf'],'pool':['tree','lda','rbf','no4','fisher'],'linear':['norm','spec','lda','no4']}
    results={};ranking=[]
    def record(tag,config):
        result={'config':config}
        for part,tab,ds in [('A',a,A),('B',b,B)]:
            p=combine(tab,config) if tag!='frozen' else tab['base']
            result[part]=test(ds,p,det,tab['y'])
        results[tag]=result
        ra=result['A'];rb=result['B']
        score=sum(w*(.6*s['F1']+.3*s['macro_F1']+.1*s['windows']['macro_AP']) for w,s in [(0.4,ra),(.6,rb)])
        if tag!='frozen':
            for key in ['A','B']:
                ref=results['frozen'][key];q=result[key]
                if q['daily_FP']>ref['daily_FP']:score-=.012*(q['daily_FP']-ref['daily_FP'])
            score-=.001*(len(config['weights'])-1)
        result['selection_score']=score
        ranking.append((float(score),tag))
        if tag=='frozen' or tag.endswith('_0'):print(tag,concise(ra),concise(rb),flush=True)
    record('frozen',dict(weights={'base':1.},bias=0.))
    for family,keys in families.items():
        par=calibrate(a,['base']+keys)
        for adj in [-.75,-.375,0,.375]:
            record(family+'_'+str(adj),dict(par,bias=par['bias']+adj))
    best=sorted(ranking,reverse=True)
    for score,tag in best[:4]:
        r=results[tag];print(tag,round(score,4),concise(r['A']),concise(r['B']),r['config'])
    (out/'selection.json').write_text(json.dumps(dict(ranking=best,variants=results),indent=2))
    pick=best[0][1]
    (out/'locked.json').write_text(json.dumps(dict(tag=pick,config=results[pick]['config'],baseline=SHA,fit_temperature='A',
        selection=['A','B'],unseen=['61-65'],time_window=[0,2.125],hop_ms=125,matching='first prediction per prompt, errors count as both FP and FN',
        detector='Frozen.decide, unchanged cooldown and smoothing'),indent=2))
