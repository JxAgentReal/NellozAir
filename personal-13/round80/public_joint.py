"""Second, exploratory experiment. Joint 14-way training using original half-second EMG shapes.
Three causal predictions are combined with the frozen subject predictor, at fixed weights.
No class identity or stage at inference, only a one-sided background penalty."""
from public_gate import *
def joint(ds,mode):
    y=supervision(ds);ok=y>=0
    z=y[ok]
    x=env(ds)[ok]
    total=np.array([.5/13]*13+[.5])
    w=total[z]/np.bincount(z)[z]
    if mode=='public':
        w[z==13]*=.70
        for key,mass in params['source_mass'].items():
            f=pub[key]
            x=np.vstack([x,f])
            z=np.r_[z,np.full(len(f),13)]
            w=np.r_[w,np.full(len(f),mass*.5/len(f))]
    assert np.allclose(np.bincount(z,weights=w),total)
    clf=ExtraTreesClassifier(n_estimators=144,min_samples_leaf=4,max_depth=20,n_jobs=4,random_state=822)
    return clf.fit(x,z,sample_weight=w*len(z))
def causal(ds,q):
    chunks=[];start=0
    for d in ds:
        n=len(d[2]);u=q[start:start+n]
        start+=n
        h=np.pad(u,((4,0),(0,0)),mode='edge')
        chunks.append(.5*u+.3*h[2:-2]+.2*h[:-4])
    return np.vstack(chunks)
def pool(p,g):
    # Prior mass 1/2 for background, 1/26 for each gesture.
    prior=np.array([.5/13]*13+[.5])
    return softmax(np.log(np.maximum(1e-12,p))+.55*np.log(.1+.9*g/prior),axis=1)
if __name__=='__main__':
    report={'note':'Exploratory. Same test sets have already been inspected. No deployment.',
       'formula':'log P + 0.55 log(0.1+0.9*Q/prior), prior=.5 for everyday, .5/13 for each gesture. Q is causal average at lags 0/250/500 ms with weights .5/.3/.2.',
       'sources':sha(dest/'sources.json'),'split':{}}
    for name,tr,key in [('plus15',old60+groups['first15'],'last5'),('plus20',old60+groups['first15']+groups['last5'],'check')]:
        ds=groups[key];score=report['split'][name]={}
        data=dict(np.load(dest/(name+'-gate.npz')))
        y=supervision(ds)
        assert np.array_equal(y,data['y'])
        log={}
        for mode in ['own','public']:
            tree=joint(tr,mode)
            raw=tree.predict_proba(env(ds))
            assert np.array_equal(tree.classes_,np.arange(14))
            tree.n_jobs=1
            file=dest/(name+'-joint-'+mode+'.joblib')
            joblib.dump(dict(tree=tree,labels=names,sources=list(pub) if mode=='public' else [],base_sha=sha(dest/(name+'.joblib')),settings=params,training_keys=[d[1] for d in tr],prior=[.5/13]*13+[.5],weight=.55),file,compress=2)
            file.with_suffix('.sha256').write_text(sha(file))
            q=pool(data['original'],causal(ds,raw))
            log[mode]=q;log[mode+'_raw']=raw
            s=score[mode]=test(ds,q,ref,y,True)
            s['checkpoint_sha']=sha(file)
            print(name,mode,concise(s),flush=True)
        np.savez_compressed(dest/(name+'-joint.npz'),**log,y=y,stream=data['stream'],t=data['t'],daily=data['daily'],valid=data['valid'])
        (dest/'joint-results.json').write_text(json.dumps(report,indent=2))
