from pathlib import Path
src=Path('select_model.py').read_text()
exec(src.split('ref=assess')[0].replace('block=-np.inf','last=-1;end=-1;block=-np.inf').replace('if t[i]<block:continue','''if t[i]<block:continue
            if release and last==k[i] and not (k[end+1:i]!=last).any():continue
            last=k[i];end=i''').replace('dict(w=w,','dict(release=release,w=w,'))
release=False
ref=assess(cv,p,*base)
candidates=[]
for w,start in [([1,1,0,0],.55),([1,1,1,1],.65),([0,1,1,1],.65),([0,1,2,0],.65)]:
 for release in [True,False]:
    for fast in [1.1,.75,.65,.6]:
        opts=np.arange(start-.15,start+.16,.05)
        stats=[]
        for a in opts:
            row=assess(cv,p,w,a,fast)
            cm=np.array(row['cm'])
            stats.append(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))-abs(a-start)*.25)
        levels=opts[np.argmax(stats,axis=0)]
        for scale in [.5,1.0]:
            gate=(start+scale*(levels-start)).round(4)
            gate[-1]=1.
            src2=src.split('def show')[0].replace('confidence>=threshold','confidence>=threshold[k]').replace('def assess','def adaptive').replace('block=-np.inf','last=-1;end=-1;block=-np.inf').replace('if t[i]<block:continue','''if t[i]<block:continue
            if release and last==k[i] and not (k[end+1:i]!=last).any():continue
            last=k[i];end=i''').replace('dict(w=w,','dict(release=release,w=w,').replace('threshold=threshold','threshold=threshold.tolist()')
            exec(src2[src2.index('def adaptive'):])
            candidates.append(adaptive(cv,p,w,gate,fast))
eligible=[r for r in candidates if r['FP']<=ref['FP'] and r['median_ms']<=ref['median_ms'] and r['dailyFP']<=ref['dailyFP']]
best=max(eligible or candidates,key=lambda r:(r['F1'],-r['FP'],-r['median_ms']))
Path('adaptive_search.json').write_text(json.dumps(candidates))
cfg=best['w'],np.array(best['threshold']),best['fast']
scores={'cv_old':ref,'cv_new':best}
for name,ds,pred in [('comparison',[d for d in dev if d[0]>=22],dict(np.load('confirm.npz'))),('historical',test,predict(joblib.load('models.joblib'),test))]:
    release=False
    scores[name+'old']=assess(ds,pred,*base)
    release=best['release']
    scores[name+'new']=adaptive(ds,pred,*cfg,export=name+'-adapted')
for key,val in scores.items():show(key,val)
Path('adaptive_report.json').write_text(json.dumps(scores,indent=2))
models=joblib.load('models.joblib')
joblib.dump(dict(models=[m for m,w in zip(models,cfg[0]) if w],weights=[w for w in cfg[0] if w],threshold=cfg[1],fast=cfg[2],classes=b.names,cooldown_s=1.7,release=release),'adaptive.joblib',compress=2)
