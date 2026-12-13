"""Three grouped tests. No new everyday data in training. Each new cue is scored exactly once per condition."""
from benchmark import *
manifest=json.load(open(dest/'manifest.json'))
sessions={Path(d['name']).stem:d['session'] for d in manifest['documents']}
early=set(d['session'] for d in json.load(open(out/'quality.json'))['documents'])
def session(d):return sessions[d[1].rsplit('-',1)[0]]
a=[d for d in groups['first15'] if session(d) in early]
b=[d for d in groups['first15'] if session(d) not in early]
c=[d for d in groups['last5'] if not d[6].any()]
assert [sum(len(d[4]) for d in ds) for ds in (a,b,c)]==[64,131,65]
assert len(set(map(session,a+b+c)))==sum(len(set(map(session,z))) for z in [a,b,c])
folds=[(a,b+c),(b,a+c),(c,a+b)]
report=dict(labels=names,protocol='Three session groups. New daily negatives excluded from training and scoring here. Each prompt assessed once per condition, never in the same model training. No threshold changes. Previously seen development data are not a blind benchmark.',folds=[])
predictions={'prior60':[],'augmented':[]}
for j,(testds,addition) in enumerate(folds):
    entry=dict(split=j,query_sessions=sorted(set(map(session,testds))),added_sessions=sorted(set(map(session,addition))),query_size=sum(len(d[4]) for d in testds),added=sum(len(d[4]) for d in addition))
    report['folds'].append(entry)
    if j<2:
        path=fit_new(old60+addition,'cv'+str(j))
        model=joblib.load(path)
        q=predictall(model,testds)['candidate']
        p=predictall(joblib.load(out/'candidate69.joblib'),testds)['candidate']
    else:
        path=dest/'plus15.joblib'
        def select(n):
            data=np.load(dest/(n+'-last5.npz'))
            mask=~data['daily']
            assert np.array_equal(data['stream'][mask],np.concatenate([np.repeat(d[1],len(d[2])) for d in c]))
            return data['candidate'][mask]
        p,q=select('prior60'),select('plus15')
    entry['checkpoint_sha']=sha(path)
    for k,prob in [('prior60',p),('augmented',q)]:
        predictions[k].append(prob)
        entry[k]=test(testds,prob,ref,supervision(testds),True)
        print(j,k,concise(entry[k]),flush=True)
ds=a+b+c
for k,prob in predictions.items():
    report[k]=test(ds,np.vstack(prob),ref,supervision(ds),True)
    print(k,concise(report[k]),flush=True)
    assert report[k]['TP']+report[k]['FN']==260
np.savez_compressed(dest/'cv.npz',**{k:np.vstack(v) for k,v in predictions.items()},y=supervision(ds),t=np.concatenate([d[3] for d in ds]),valid=np.concatenate([d[5] for d in ds]),stream=np.concatenate([np.repeat(d[1],len(d[3])) for d in ds]))
(dest/'cv.json').write_text(json.dumps(report,indent=2))
