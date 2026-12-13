"""Secondary personal calibration study. It never replaces classes in the 13-way model."""
from band_replay import *
@torch.inference_mode()
def inputs(net,f):
    with np.load(OUT/f) as z:
        x=tensor(z['x']);y=z['labels'];rounds=z['round'];cue=z['cue']
    features=((expanded(x)-net.mean)*net.inv).clamp(-6,6)
    embed=net.layers[:-1](features)
    assert embed.shape[1]==128
    return torch.cat([embed,x[:,158:190]],dim=1).numpy().astype('d'),y,rounds,cue
def fit(x,y):
    mask=y>=0
    x=x[mask]
    mu=x.mean(0);sd=x.std(0).clip(.0001)
    x=(x-mu)/sd
    target=np.eye(3)[y[mask]]
    intercept=target.mean(0)
    weights=np.linalg.solve(x.T@x + np.eye(x.shape[1])*.08*len(x),x.T@(target-intercept))
    return dict(mean=mu,sd=sd,weights=weights,intercept=intercept)
def apply(model,x):
    return ((x-model['mean'])/model['sd'])@model['weights']+model['intercept']
def score_core(pred,y,ids):
    m=y>=0
    label=y[m]
    estimate=pred[m].argmax(1)
    mat=np.bincount(3*label+estimate,minlength=9).reshape(3,3)
    aps={name:average_precision(label==j,pred[m,j],False)[0] for j,name in [(1,'fist'),(2,'open')]}
    return dict(scored_frames=int(m.sum()),cues=len(np.unique(ids[m])),accuracy=float(np.mean(label==estimate)),
                confusion_matrix=mat.tolist(),AP=aps,macro_AP_two_postures=float(np.mean(list(aps.values()))))
def main():
    conf=read('locked.json')
    assert conf['best_new']=='L' and sha(OUT/'L.pt')==conf['hashes']['L']
    split=json.loads((ARCH.parent/'fist-meta-seed612.json').read_text(encoding='utf8'))
    trainfiles=split['training_rounds'];testfiles=split['test_rounds']
    assert not set(trainfiles)&set(testfiles)
    def span(r):
        rows=json.loads((legacy/'nelloz-training'/'fist'/(r+'.json')).read_text(encoding='utf8'))['trials']
        ticks=[a['ms']-450 for a in rows if a['label'] in ('rest','fist','open')]
        return min(ticks)-2200,max(ticks)+1250
    spans=sorted(span(k) for k in trainfiles+testfiles)
    gaps=[b[0]-a[1] for a,b in zip(spans,spans[1:])]
    assert min(gaps)>0
    net,_=load('L')
    x,y,r,ids=inputs(net,'band_training.npz')
    out=np.empty((len(x),3),'d')
    pred={}
    for i in np.unique(r):
        m=r==i
        model=fit(x[~m],y[~m])
        out[m]=apply(model,x[m])
        pred[str(i)]=score_core(out[m],y[m],ids[m])
    cv=score_core(out,y,ids)
    model=fit(x,y)
    np.savez(OUT/'personal_probe.npz',**model,order=['rest','fist','open'],parent_sha256=conf['hashes']['L'])
    test_x,test_y,t,tc=inputs(net,'band_features.npz')
    with np.load(OUT/'personal_probe.npz') as saved:
        test_out=apply(saved,test_x)
    result=score_core(test_out,test_y,tc)
    per_round={str(i):score_core(test_out[t==i],test_y[t==i],tc[t==i]) for i in np.unique(t)}
    np.savez(OUT/'personal_predictions.npz',cv_scores=out,cv_round=r,cv_label=y,test_scores=test_out,test_round=t,test_label=test_y)
    write('personal_result.json',dict(parent='L',protocol_sha256=sha(OUT/'personal_protocol.json'),
            probe_sha256=sha(OUT/'personal_probe.npz'),class_order=['rest','fist','open'],min_session_gap_ms=min(gaps),
            cross_validation=cv,cv_rounds=pred,historical_test=result,test_rounds=per_round,
            physical_13_class_mAP=None,scope='Prompt-core proxy for two postures and rest in old same-person beat exercises. Not event spotting, not independent everyday use. No hyperparameter search.'))
    print('out-of-round',cv,'historical',result)
if __name__=='__main__':main()
