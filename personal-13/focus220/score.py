"""One-to-one causal event replay, prior settings, matched splits. No windows from a test run go into fitting for that split."""
import sys
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'three_stage'))
from cascade import *
from scipy.special import softmax
old=root/'focus120'
pars,cfg=joblib.load(here/'decision.joblib')
pol=json.load(open(here/'variants.json'))['primary']
names=pars['classes'][:13]
sp=json.load(open(out/'splits.json'))
newdb=joblib.load(out/'focus.joblib')
db={}
def save(name,doc):
    (out/name).write_text(json.dumps(doc,indent=2,allow_nan=False))
def load(tag):
    if tag in ('fresh','within'):
        f=dict(np.load(out/'fresh.npz'))
        keys=list(newdb) if tag=='fresh' else sp[tag]['test']
        ds=[newdb[k] for k in keys]
        keep=np.isin(f['run'],keys)
        prior,base,g,ctx,y=[f[k][keep] for k in ('prior','base','gate','ctx','label')]
        assert list(f['run'][keep])==[d[1] for d in ds for _ in d[3]]
    else:
        if not db: db.update(joblib.load(here/'cache.joblib'))
        ds=[db[k] for k in sp[tag]['test']]
        f=np.load(old/(tag+'-scores.npz'))
        prior=f['refit'];base=np.load(here/(tag+'.npy'));y=f['y']
        assert np.array_equal(f['runs'],np.concatenate([np.repeat(d[1],len(d[3])) for d in ds]))
        g=np.load(here/(tag+'_intent.npz'))['mined'];ctx=np.load(here/(tag+'_context.npy'))
    assert np.array_equal(y,np.concatenate([d[9] for d in ds]))
    extra=None
    if tag!='fresh':
        v=[np.load(out/(tag+suffix+'.npy')) for suffix in ['_net0_551','_net1_552','_net1_553']]
        extra=.5*v[0]+.25*(v[1]+v[2])
    return ds,y,prior,base,g,ctx,extra
def probs(pack,opt):
    ds,y,prior,base,g,ctx,extra=pack
    if opt is None:return prior
    z=(1-opt['weight'])*np.log(np.maximum(base,1e-10))+opt['weight']*extra
    z[:,13]+=opt['bg']
    return softmax(z/opt['temperature'],axis=1)
fixed=dict(weight=.35,bg=0,temperature=1.,intent=.35)
def report(pack,q,intent=.35,full=False):
    ds,y,prior,base,g,ctx,extra=pack
    r=replay(ds,q,g,Cascade(pars,cfg,dict(pol,min_intent=intent)),full,ctx)
    assert r['TP']+r['FN']==sum(len(d[4]) for d in ds)
    assert np.allclose(q.sum(1),1) and np.all(q>0)
    day=np.concatenate([d[6] for d in ds])
    valid=(y>=0)&~day
    cols=np.unique(y[valid&(y<13)])
    ap=average_precision_score(y[valid,None]==cols,q[valid][:,cols],average=None)
    def ppl(m):
        return float(np.exp(-np.log(q[m,y[m]]).mean())) if m.any() else None
    r.update(mAP=float(ap.mean()),AP=dict(zip([names[k] for k in cols],ap)),
        gesture_F1=2*r['TP']/(2*r['TP']+r['FP']-r['daily_FP']+r['FN']),
        PPL=ppl(valid&(y<13)),PPL_with_rest=ppl(valid),daily_PPL=ppl(day&(y==13)),
        per_class_ppl={names[k]:ppl(y==k) for k in cols},window_count=int((valid&(y<13)).sum()))
    pred=q.argmax(axis=1)
    active=valid&(y<13)
    r['window_accuracy']=float((pred[active]==y[active]).mean())
    for i,k in enumerate(names):
        c=r['per_class'][k]
        m=(y==i)
        c['windows']=int(m.sum())
        c['correct_windows']=int((pred[m]==i).sum())
        c['window_accuracy']=float((pred[m]==i).mean()) if m.any() else None
        c['hit_rate']=c['hit']/c['total'] if c['total'] else None
        c['PPL']=ppl(m)
        c['FP_gesture_stream']=c['FP']-sum(e.get('everyday',False) and e['predicted']==i for e in r['events'])
    return r
def concise(r):
    return ' '.join(k+'='+str(round(r[k],4)) for k in ['mAP','PPL','TP','FP','FN','daily_FP','gesture_F1'])
def score(tag):
    p=load(tag)
    rules={'prior':None}
    if tag!='fresh':rules.update(json.load(open(out/'lock.json')))
    raw=dict(y=p[1],t=np.concatenate([d[3] for d in p[0]]),day=np.concatenate([d[6] for d in p[0]]),gate=p[4],ctx=p[5],
        runs=np.concatenate([np.repeat(d[1],len(d[3])) for d in p[0]]))
    results={}
    for name,opt in rules.items():
        raw[name]=q=probs(p,opt)
        r=report(p,q,(opt or fixed)['intent'],True)
        if name=='prior' and tag not in ('within','fresh'):
            prior=json.load(open(old/(tag+'.json')))['refit']
            assert r['confusion']==prior['confusion'] and abs(r['mAP']-prior['mAP'])<1e-6
        results[name]=r
        print(tag,name,concise(r),flush=True)
    save(tag+'.json',results)
    np.savez_compressed(out/(tag+'-scores.npz'),**raw)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        score(tag)
