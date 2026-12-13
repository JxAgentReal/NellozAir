"""Select a stricter, history-only decision rule without training on evaluation sessions."""
from evaluate import *
def run(info,pack,save=False):
    ds,y,day,g,ctx,a=pack
    q=mixture(json.load(open(out/'lock.json'))['candidate'],a)
    off=0
    z=[]
    for d in ds:
        n=len(d[3]);v=g[off:off+n];off+=n
        h=np.pad(v,(info['lag']-1,0),mode='edge')
        z.append(np.convolve(h,np.ones(info['lag'])/info['lag'],mode='valid'))
    threshold=np.asarray(pars['threshold']).copy().astype(float)
    threshold[:13]+=info['delta']
    decision=Cascade(dict(pars,threshold=threshold),cfg,dict(pol,min_intent=info['intent'],context_limit=info['context']))
    r=replay([d[:7] for d in ds],q,np.concatenate(z),decision,save,ctx)
    r['setting']=info;r['gesture_F1']=2*r['TP']/(2*r['TP']+r['FP']-r['daily_FP']+r['FN'])
    return r
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='lock':
            pack=inputs('dev')
            opt=[run(dict(lag=lag,delta=delta,intent=gate,context=ctx),pack) for lag in [1,3] for delta in [0,.05,.1] for gate in [.35,.45,.5,.55,.6] for ctx in [.65,.8]]
            valid=[r for r in opt if r['daily_FP']<=1]
            best=max(valid or opt,key=lambda r:r['F1']-.01*r['daily_FP']-.00002*r['cue_to_hit_ms'][0])
            (out/'confirm_lock.json').write_text(json.dumps(best['setting']))
            (out/'confirm_dev.json').write_text(json.dumps(opt))
            print('locked',best['setting'],best['TP'],best['FP'],best['daily_FP'])
        else:
            report=run(json.load(open(out/'confirm_lock.json')),inputs(tag),True)
            print(tag,report['TP'],report['FP'],report['FN'],report['daily_FP'],report['gesture_F1'])
            (out/('confirm_'+tag+'.json')).write_text(json.dumps(report,indent=2))
