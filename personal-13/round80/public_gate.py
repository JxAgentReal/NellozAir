"""Train an auxiliary negative-evidence classifier with identical personal data & fixed decisions."""
from benchmark import *
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from envelope import personal
pub=joblib.load(dest/'public.joblib')
personal_features=joblib.load(dest/'envelopes.joblib')
params={'source_mass':{'uci':.075,'pinch':.075,'roshambo':.05,'uji':.10},'min_gate':.5,'strength':[.45,1.0,1.8],'primary':1.0,'seed':1280,'trees':128}
def env(ds):return np.vstack([personal_features[d[1]] for d in ds])
def fitgate(ds,source):
    y=supervision(ds);sel=y>=0
    z=(y[sel]==13).astype('i4')
    x=env(ds)[sel]
    weight=np.where(z==0,.5/(z==0).sum(),.5/(z==1).sum())
    mass={k:v for k,v in params['source_mass'].items() if k in source}
    weight[z==1]*=1-sum(mass.values())
    for k,m in mass.items():
        x=np.vstack([x,pub[k]])
        z=np.r_[z,np.ones(len(pub[k]),dtype='i4')]
        weight=np.r_[weight,np.full(len(pub[k]),.5*m/len(pub[k]))]
    assert np.allclose(np.bincount(z,weights=weight),[.5,.5])
    tree=ExtraTreesClassifier(n_estimators=params['trees'],min_samples_leaf=6,max_depth=19,n_jobs=4,random_state=params['seed'])
    return tree.fit(x,z,sample_weight=weight*len(z))
def applygate(p,quiet,strength):
    # A one-sided correction to no-command evidence. No changes to the order among gestures.
    v=np.clip(quiet,.015,.985)
    logits=np.log(np.maximum(1e-12,p))
    logits[:,13]+=strength*np.maximum(0,np.log(v/(1-v)))
    return softmax(logits,axis=1)
def evaluate(name,tr,ds,target):
    preds=np.load(dest/(name+'-'+target+'.npz'))
    y=supervision(ds)
    assert np.array_equal(preds['stream'],np.concatenate([np.repeat(d[1],len(d[2])) for d in ds]))
    assert np.array_equal(preds['y'],y)
    base=preds['candidate']
    data={'no_gate':test(ds,base,ref,y,True)}
    store={'original':base,'y':y,'stream':preds['stream'],'t':preds['t'],'valid':preds['valid'],'daily':preds['daily']}
    compare=env(ds)
    for tag,sources in [('own',[]),('rest',['uci','pinch','roshambo']),('all',list(pub))]:
        tree=fitgate(tr,sources)
        quiet=tree.predict_proba(compare)[:,1]
        tree.n_jobs=1
        path=dest/(name+'-gate-'+tag+'.joblib')
        joblib.dump(dict(tree=tree,settings=params,sources=sources,base_sha=sha(dest/(name+'.joblib')),training_keys=[d[1] for d in tr]),path,compress=2)
        (path.with_suffix('.sha256')).write_text(sha(path))
        store[tag]=quiet
        val=data[tag]=dict(sha=sha(path),sources=sources,windows=sum(len(pub[k]) for k in sources),auc=roc_auc_score(y[y>=0]==13,quiet[y>=0]),scores={})
        for beta in params['strength']:
            q=applygate(base,quiet,beta)
            scores=val['scores'][str(beta)]=test(ds,q,ref,y,True)
            if beta==1.:store[tag+'_primary']=q
            print(name,tag,beta,concise(scores),flush=True)
    np.savez_compressed(dest/(name+'-gate.npz'),**store)
    return data
if __name__=='__main__':
    report={'settings':params,'method':'Primary = 1.0, same strength across conditions. +/- strength is a sensitivity analysis. No per-class tuning. Personal held-out data only. No estimator sees its evaluation session during fitting. Earlier development results inspected.',
            'sources_hash':sha(dest/'sources.json'),'split':{}}
    for name,tr,key in [('plus15',old60+groups['first15'],'last5'),('plus20',old60+groups['first15']+groups['last5'],'check')]:
        report['split'][name]=evaluate(name,tr,groups[key],key)
        (dest/'public-results.json').write_text(json.dumps(report,indent=2))
