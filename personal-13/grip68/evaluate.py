from policy import *
from binary import fit3
import hashlib
def run():
    config=json.load(open('stack.json'))
    results=dict(protocol='Development session A (35 rounds), historical comparison session B (5 rounds), plus daily. B results previously inspected, including first fusion candidate. Simulated always selected for copying, always ready to paste for opening. No OS actions. Candidate refractory 2.5 seconds, match [cue,cue + 2.125s]. Window labels .68 to 1.81s after cue plus negatives outside [0,2.35s].')
    for part,ds,train,label in [('A',A,old,'old_A'),('B',B,old+A,'plus35_B')]:
        p=baseline(ds,label)
        if Path('measure'+part+'.npz').exists():
            saved=np.load('measure'+part+'.npz')
            assert np.allclose(p,saved['base'])
            fast=saved['short']
            tree=saved['specialist']
        elif part=='A':
            fast=np.load('A.npz')['lda1']
            tree=np.load('shortA.npz')['tree01']
        else:
            fast=fit(train,'lda',True).predict_proba(data(ds))
            tree=fit3(train,'tree',True,False).predict_proba(data(ds))
        aux=build_aux(p,fast,tree,config)
        y=supervision(ds)
        cal=mix(p,fast,config['temperature'])
        np.savez_compressed('measure'+part+'.npz',base=p,short=fast,specialist=tree,calibrated=cal,y=y,
            times=np.concatenate([d[3] for d in ds]),keys=np.concatenate([np.repeat(d[1],len(d[2])) for d in ds]))
        res={}
        for tag,prob,klass,ex in [('before',p,before,None),('after',cal,personal,aux)]:
            s=stats(prob,y)
            show(part+tag,s)
            res[tag]=dict(windows=s,candidates=report(ds,p,ex,klass))
        results[part]=res
        Path('evaluation.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':run()
