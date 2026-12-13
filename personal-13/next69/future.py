from evaluate69 import *
from collections import Counter
if __name__=='__main__':
    prefix=sys.argv[1] if len(sys.argv)>1 else 'future'
    ds,s=joblib.load(out/(prefix+'.joblib'));feat.update(s)
    quality=json.load(open(out/(prefix+'-quality.json')))
    initial=json.load(open(out/'quality.json'))
    for field in ('session','stream_sha256'):
        assert not {d[field] for d in quality['documents']} & {d[field] for d in initial['documents']}
    det=Frozen();y=supervision(ds)
    report=dict(labels=names,matched='Same prompts in later session. No new everyday block. Trigger scoring before Windows contact and selection rules.',
        audit_sha=sha(out/(prefix+'-quality.json')),split=[dict(run=d[1],round=d[0],events=d[4]) for d in ds])
    arrays=dict(y=y,t=np.concatenate([d[3] for d in ds]),key=np.concatenate([np.repeat(d[1],len(d[3])) for d in ds]))
    for tag in ['candidate69','full69']:
        path=out/(tag+'.joblib')
        assert sha(path)==(out/(tag+'.sha256')).read_text().strip()
        model=joblib.load(path)
        assert not set(model['training_keys'])&set(s)
        preds=predictall(model,ds)
        record=report[tag]={'sha256':sha(path),'train':model['n_prompts'],'config':model['config']}
        for method in ['base','candidate']:
            arrays[tag+method]=preds[method]
            sc=record[method]=test(ds,preds[method],det,y,True)
            print(tag,method,concise(sc),sc['cue_to_hit_ms'],[c['hit'] for c in sc['per_class'].values()],flush=True)
    assert report['candidate69']['config']==report['full69']['config']
    assert report['candidate69']['train']+64==report['full69']['train']
    def hits(tag):
        return {(v['round'],v['actual']) for v in report[tag]['candidate']['events'] if v['actual']==v['predicted']}
    a,b=map(hits,['candidate69','full69'])
    report['changes']=dict(gained=sorted(b-a),lost=sorted(a-b),common_hits=len(a&b))
    print(report['changes'])
    (out/(prefix+'-results.json')).write_text(json.dumps(report,indent=2))
    np.savez_compressed(out/(prefix+'-predictions.npz'),**arrays)
