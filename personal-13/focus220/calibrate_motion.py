from motion_eval import *
from calibration import fit,transform
def evaluate(tag):
    data=unpack(tag)
    pack=data[0]
    ds,y,_,_,g,c,_=pack
    day=np.concatenate([d[6] for d in ds])
    rules=json.loads((dest/'policy.json').read_text())
    q=fuse(data,rules['posterior'])
    if tag=='dev':
        cases=[]
        for strength,robust in itertools.product([.03,.10,.25,.5],[.0,.2,.4]):
            weights=fit(q,g,c,y,day,strength,robust)
            qq=transform(q,g,c,weights)
            r=report(pack,qq,.35)
            # Favor shrinkage on this small development set and keep the original action policy locked.
            risk=np.log(r['PPL'])+.3*np.log(r['PPL_with_rest'])+.3*np.log(r['daily_PPL'])+.2*np.log(max(r['per_class_ppl'].values()))+.02*np.linalg.norm(np.array(weights[1:]))
            cases.append(dict(strength=strength,robust=robust,weights=weights,risk=risk,peak=max(r['per_class_ppl'].values()),PPL=r['PPL'],daily=r['daily_PPL'],with_rest=r['PPL_with_rest']))
        save('motion/calibration_candidates.json',cases)
        winner=min(cases,key=lambda v:v['risk'])
        print('calibration',winner)
        save('motion/calibration.json',winner)
    fit_spec=json.load(open(dest/'calibration.json'))
    calibrated_q=transform(q,g,c,fit_spec['weights'])
    r=execute(data,calibrated_q,rules['confirm'],True,report(pack,calibrated_q,.35,True))
    print(tag,concise(r),round(r['window_accuracy'],4),round(max(r['per_class_ppl'].values()),3),'with rest',r['PPL_with_rest'],'daily',r['daily_PPL'],flush=True)
    print({k:round(p,3) for k,p in r['per_class_ppl'].items()})
    save('motion/'+tag+'-calibration.json',r)
    np.savez_compressed(dest/(tag+'-calibrated.npz'),calibrated=calibrated_q,labels=y,day=day)
if __name__=='__main__':
    for t in sys.argv[1:]:evaluate(t)
