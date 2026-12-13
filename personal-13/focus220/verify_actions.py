"""Learn a causal trigger check on historical development recordings only. No added waiting."""
from motion_eval import *
from calibration import transform
class Trigger:
    def __init__(self,rules):
        self.p=pars
        self.rules=rules
        self.engine=Cascade(pars,cfg,dict(pol,min_intent=rules['gate']))
        self.recent=deque(maxlen=4)
    def reset(self):
        self.engine.reset()
        self.recent.clear()
    def step(self,t,g,classify,ctx):
        features=classify()
        self.recent.append(features[14:])
        proposal=self.engine.step(t,g,lambda:features[:14],ctx)
        if proposal is None:return None
        return accept(proposal,list(self.recent),self.rules)
def accept(proposal,recent,rules):
    q=np.mean(recent[-rules['span']:],axis=0)
    j=int(np.argmax(q[:13]))
    if q[j]<rules['floor']:return None
    if proposal!=j and q[j]<rules['disagree']:return None
    return j
def raw_posterior(tag,data):
    policy=json.load(open(dest/'policy.json'))
    cal=json.load(open(dest/'calibration.json'))
    raw=fuse(data,policy['posterior'])
    return transform(raw,*data[0][4:6],cal['weights'])
def eval_policy(data,q,op,detail=False):
    pack=data[0];ds=pack[0]
    v=replay(ds,np.c_[data[-1],q],pack[4],Trigger(op),detail,pack[5])
    v['gesture_F1']=2*v['TP']/(2*v['TP']+v['FP']-v['daily_FP']+v['FN'])
    return v
def run(tag):
    data=unpack(tag)
    q=raw_posterior(tag,data)
    if tag=='dev':
        cases=[]
        for gate,span,floor,disagree in itertools.product([.30,.35,.40],[1,2,3],[.30,.45,.55],[0,.70,.9]):
            op=dict(gate=gate,span=span,floor=floor,disagree=disagree)
            v=eval_policy(data,q,op)
            merit=v['F1']-.01*v['daily_FP']-.00001*v['cue_to_hit_ms'][0]
            cases.append(dict(options=op,merit=merit,**{k:v[k] for k in ('TP','FP','FN','F1','daily_FP')}))
        save('motion/confirmation_grid.json',cases)
        ok=[v for v in cases if v['TP']>=56 and v['daily_FP']<=2]
        pick=max(ok or cases,key=lambda v:v['merit'])
        print('picked',pick)
        save('motion/accept.json',pick['options'])
    op=json.loads((dest/'accept.json').read_text())
    res=eval_policy(data,q,op,True)
    base=json.loads((dest/(tag+'-calibration.json')).read_text())
    for k in ('PPL','PPL_with_rest','daily_PPL','per_class_ppl','AP','mAP','window_accuracy','window_count'):
        res[k]=base[k]
    for j,k in enumerate(names):
        cl=res['per_class'][k]
        cl.update({r:base['per_class'][k][r] for r in ['windows','correct_windows','window_accuracy','PPL']})
        cl['hit_rate']=cl['hit']/cl['total'] if cl['total'] else None
        cl['FP_gesture_stream']=cl['FP']-sum(e.get('everyday',False) and e['predicted']==j for e in res['events'])
    print(tag,concise(res),res['cue_to_hit_ms'])
    save('motion/'+tag+'-final.json',res)
if __name__=='__main__':
    for t in sys.argv[1:]:run(t)
