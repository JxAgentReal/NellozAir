from pathlib import Path
import numpy as np,json,joblib,sys,itertools
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'three_stage'))
from cascade import replay
from sklearn.metrics import average_precision_score
from engine import *
prior=here.parent/'focus220/motion'
classes=joblib.load(here.parent/'three_stage/decision.joblib')[0]['classes']
def save(name,v):
    (here/(name+'.json')).write_text(json.dumps(v,indent=2,allow_nan=False))
def load(tag):
    a=dict(np.load(here/(tag+'.npz')))
    a['rest']=np.load(here/(tag+'-rest.npy'))
    return a,joblib.load(here/(tag+'-streams.joblib'))
def compute(a,params):
    return frame(a['q'],a['trig'],a['g'],a['ctx'],a['rest'],params)
def metrics(q,a):
    y=a['y'];d=a['day'];active=(y>=0)&(y<13);neg=(y==13)&~d
    classes_used=np.unique(y[active]);sel=active|neg
    loss=-np.log(np.clip(q[np.arange(len(y)),y],1e-12,1))
    predict=q.argmax(1)
    def ppl(m):return float(np.exp(loss[m].mean())) if m.any() else None
    def acc(m):return float(np.mean(y[m]==predict[m])) if m.any() else None
    ap=average_precision_score(y[sel,None]==classes_used,q[sel][:,classes_used],average=None)
    return dict(PPL=ppl(active),window_accuracy=acc(active),daily_PPL=ppl(d),daily_accuracy=acc(d),
        pause_PPL=ppl(neg),pause_accuracy=acc(neg),all_PPL=ppl(y>=0),mAP=float(ap.mean()),
        per_class_ppl={classes[i]:ppl(y==i) for i in classes_used},
        class_accuracy={classes[i]:acc(y==i) for i in classes_used},
        AP=dict(zip([classes[i] for i in classes_used],ap)))
def evaluate(ds,keys,conf,score,opt,full=False):
    model=Confirm(opt)
    offset=0;tp=fp=fn=bad=0;times=[];emissions=[]
    mat=np.zeros((14,14),int)
    for _,key,_,t,e,v,day in ds:
        used=set();model.reset()
        for i,s in enumerate(t):
            j=offset+i
            k=model.step(s,keys[j],conf[j],score[j])
            if k is None or not v[i]:continue
            k=int(k)
            label=13
            hit=next((b for b,(start,pose) in enumerate(e) if b not in used and 0<=s-start<=2.125),None)
            if hit is not None:
                used.add(hit);start,label=e[hit]
                if label==k:times.append((s-start)*1000)
            elif day[i]:bad+=1
            mat[label,k]+=1
            if full:emissions.append(dict(run=key,seconds=float(s),actual=label,predicted=k,everyday=bool(day[i])))
        for b,(start,pose) in enumerate(e):
            if b not in used:
                mat[pose,13]+=1
                if full:emissions.append(dict(run=key,cue=float(start),actual=pose,predicted=None))
        offset+=len(t)
    assert offset==len(keys)
    tp=int(mat.trace());fp=int(mat[:,:13].sum())-tp;fn=int(mat[:13].sum())-tp
    result=dict(TP=tp,FP=fp,FN=fn,daily_FP=bad,F1=2*tp/(2*tp+fp+fn),
        gesture_F1=2*tp/(2*tp+fp-bad+fn),recall=tp/(tp+fn),precision=tp/max(1,tp+fp),
        cue_to_hit_ms=np.percentile(times,[50,95]).tolist() if times else None)
    if full:
        result.update(confusion=mat.tolist(),events=emissions,per_class={k:dict(hit=int(mat[j,j]),total=int(mat[j].sum()),FP=int(mat[:,j].sum()-mat[j,j])) for j,k in enumerate(classes[:13])})
    return result
def select():
    a,ds=load('dev')
    before=metrics(a['q'],a)
    # Choose only from historical development by event errors, explicit continuous negatives and timing.
    options=[]
    for mix,neutral in itertools.product([[.22,.18,.27,.33],[.30,.20,.20,.30],[.20,.30,.15,.35],[.30,.15,.4,.15],[.35,.35,0.,.30]],[.32,.42,.52,.62]):
        par=dict(activity_mix=mix,neutral=neutral)
        p,level=compute(a,par)
        m=metrics(p,a)
        for classic in [0.,.15,.30]:
            pred=candidate(p,a['trig'],level,dict(par,classic=classic))
            for votes,threshold in itertools.product([2,3,4],[.57,.63,.69,.75,.81]):
                opt=dict(par,classic=classic,threshold=threshold,votes=votes)
                r=evaluate(ds,*pred,opt)
                value=r['gesture_F1']-.026*r['daily_FP']-.00004*r['cue_to_hit_ms'][0]-.065*np.log(m['daily_PPL'])-.055*np.log(m['pause_PPL'])-.025*np.log(m['PPL'])
                options.append(dict(policy=opt,merit=value,peak=max(m['per_class_ppl'].values()),daily=m['daily_PPL'],**r))
    ok=[v for v in options if v['peak']<3.5 and v['TP']>=56 and v['daily_FP']<=1]
    # Prefer broad operating regions. Nearby threshold performance contributes 40%.
    for i,x in enumerate(options):
        x['stable']=.6*x['merit']+.4*np.mean([v['merit'] for v in options[max(0,i-1):i+2] if v['policy']['votes']==x['policy']['votes']])
    best=max(ok or options,key=lambda x:x['stable'])
    save('dev-options',options)
    save('policy',best['policy'])
    print('chosen',best,'eligible',len(ok),flush=True)
def benchmark(tag):
    rule=json.load(open(here/'policy-gate.json'))
    a,ds=load(tag)
    p,level=compute(a,rule)
    pred=candidate(p,a['trig'],level,rule,a['ctx'])
    results={}
    for name,q in [('win67',a['win']),('previous',a['q']),('new',p)]:
        summary=metrics(q,a)
        if name=='new':r=evaluate(ds,*pred,rule,True)
        elif name=='previous':r=json.load(open(prior/(tag+'-final.json')))
        else:r=json.load(open(here/(tag+'-windows.json')))
        summary.update({k:r[k] for k in ('TP','FP','FN','F1','daily_FP','gesture_F1','precision','recall','per_class','events','confusion','cue_to_hit_ms')})
        summary['daily_seconds']=float(a['day'].sum())/8
        print(tag,name,*(round(summary[k],4) if summary[k]!=None else None for k in ['TP','FP','FN','daily_FP','gesture_F1','PPL','window_accuracy','daily_PPL','daily_accuracy','pause_accuracy','mAP']),round(max(summary['per_class_ppl'].values()),3),round(r['cue_to_hit_ms'][0]),flush=True)
        results[name]=summary
    np.savez_compressed(here/(tag+'-scores.npz'),p=p,level=level,k=pred[0],confidence=pred[1],score=pred[2])
    opts=json.load(open(here/'dev-gate-selection.json'))
    for votes in (2,3):
        alt=max((c for c in opts if c['policy']['votes']==votes and c['daily_FP']<=1),key=lambda j:(j['stable'],j['policy']['independent']))['policy']
        altp,altlevel=compute(a,alt)
        r=evaluate(ds,*candidate(altp,a['trig'],altlevel,alt,a['ctx']),alt,True)
        results['votes'+str(votes)]=dict(policy=alt,**r)
        print(tag,votes,*(round(r[k],4) for k in ['TP','FP','FN','daily_FP','gesture_F1']),round(r['cue_to_hit_ms'][0]))
    save(tag+'-comparison',results)
if __name__=='__main__':
    for t in sys.argv[1:]:
        if t=='select':select()
        else:benchmark(t)
