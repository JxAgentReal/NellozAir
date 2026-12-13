"""Keep the calibrated posterior. Test an independent veto using the fixed classical model's evidence.
Tune only on historical dev, never retune against transfer/current/within/nodaily.
"""
from select_ppl import *
def verify_intent(gate,base,q,min_prob,kind):
    # Scalar and batch support. Gate candidates lacking agreement from pre-existing EMG classifiers.
    klass=q.argmax(-1)
    if kind=='specific':
        evidence=np.take_along_axis(base,klass[...,None],axis=-1)[...,0]
    else:evidence=1-base[...,13]
    return np.where((klass==13)|(evidence>=min_prob),gate,0.)
def evaluate_gate(data,q,opt,full=False):
    pack=data[0]
    ds,y,prior,base,g,ctx,extra=pack
    gv=verify_intent(g,base,q,opt['min_prob'],opt['kind'])
    p=ds,y,prior,base,gv,ctx,extra
    if full:return report(p,q,opt['gate'],True)
    result=replay(ds,q,gv,Cascade(pars,cfg,dict(pol,min_intent=opt['gate'])),False,ctx)
    return {f:result[f] for f in ('TP','FP','FN','daily_FP','F1','cue_to_hit_ms')}
def run(tag):
    data=inputs(tag)
    post=json.load(open(folder/'policy.json'))['main']
    q=calibrated(data,post)
    if tag=='dev':
        cases=[]
        for kind,levels in [('specific',[0,.01,.025,.05,.1,.2,.3]),('motion',[.1,.2,.3,.4,.5])]:
            for prob,gate in itertools.product(levels,[.3,.35,.4,.45]):
                opt=dict(kind=kind,min_prob=prob,gate=gate)
                r=evaluate_gate(data,q,opt)
                value=r['F1']-.008*r['daily_FP']-.00001*r['cue_to_hit_ms'][0]
                cases.append(dict(options=opt,merit=value,**r))
        # Prefer retained recall at low daily false activation rates.
        valid=[x for x in cases if x['TP']>=57 and x['daily_FP']<=2]
        win=max(valid or cases,key=lambda x:(x['merit'],x['TP'],-abs(x['options']['gate']-.35)))
        save('ppl/veto_grid.json',cases)
        save('ppl/veto.json',win['options'])
        print('dev choice',win,flush=True)
    opt=json.loads((folder/'veto.json').read_text())
    r=evaluate_gate(data,q,opt,True)
    assert r['per_class_ppl']==json.load(open(folder/(tag+'.json')))['main']['per_class_ppl']
    print(tag,concise(r),r['cue_to_hit_ms'],r['daily_PPL'],r['PPL_with_rest'],flush=True)
    save('ppl/'+tag+'-verified.json',r)
if __name__=='__main__':
    for tag in sys.argv[1:]:run(tag)
