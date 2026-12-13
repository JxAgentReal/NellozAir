"""Paired locked comparisons, no optimization on the evaluation samples."""
import sys
from pathlib import Path
dest=Path(__file__).resolve().parent
sys.path.insert(0,str(dest.parent/'next69'))
from evaluate69 import *
from collections import Counter
import sklearn,platform
groups,newfeat=joblib.load(dest/'features.joblib')
feat.update(newfeat)
config=json.load(open(out/'locked.json'))
ref=Frozen()
old60=old+A+B
scenarios={}
result=dict(policy=config,classes=names,manifest_sha=sha(dest/'manifest.json'),environment=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__),
  note='Same parameters for every fit. Test group last5 = 76-80 and new everyday recordings. Check = previously separate check sessions with no shared training sessions. Old check subjects or sessions already in older training are excluded. Cue labels are prompts. All predictions before Windows routing.',
  models={},scores={})
def fit_new(ds,name):
    base=trainbase(ds)
    models={k:train_variant(k,ds) for k in config['config']['weights'] if k!='base'}
    for m in list(models.values())+base:
        if hasattr(m,'n_jobs'):m.n_jobs=1
    obj=dict(models=models,base=base,config=config['config'],labels=names,policy=config,training_keys=[d[1] for d in ds],
       n_prompts=sum(len(d[4]) for d in ds),aux_count=len(extra))
    file=dest/(name+'.joblib')
    joblib.dump(obj,file,compress=2)
    (dest/(name+'.sha256')).write_text(sha(file))
    return file
def run(name,file,sets):
    assert sha(file)==file.with_suffix('.sha256').read_text().strip()
    model=joblib.load(file)
    result['models'][name]=dict(sha256=sha(file),file=str(file),training_gestures=model['n_prompts'],aux=model['aux_count'],keys=model['training_keys'])
    for k in sets:
        ds=scenarios[k]
        assert not set(model['training_keys']).intersection(d[1] for d in ds)
        y=supervision(ds)
        tab=predictall(model,ds)
        np.savez_compressed(dest/(name+'-'+k+'.npz'),**tab,t=np.concatenate([d[3] for d in ds]),y=y,
          stream=np.concatenate([np.repeat(d[1],len(d[3])) for d in ds]),valid=np.concatenate([d[5] for d in ds]),daily=np.concatenate([d[6] for d in ds]))
        for typ in ['base','candidate']:
            s=test(ds,tab[typ],ref,y,True)
            result['scores'][name+'-'+k+'-'+typ]=s
            assert s['TP']+s['FN']==sum(len(d[4]) for d in ds)
            print(name,k,typ,concise(s),s['daily_seconds'],s['cue_to_hit_ms'],flush=True)
        (dest/'partial.json').write_text(json.dumps(result,indent=2))

prior=dest.parent/'round80'
g,f=joblib.load(prior/'features.joblib');feat.update(f)
base80=old60+g['first15']+g['last5']
positive=base80+groups['continuation']+groups['custom']
all100=positive+groups['daily']
result['note']='Historical check, fixed protocol. New daily not used in nodaily or previous. All prompts proxy labels.'
scenarios={'check':g['check'],'challenge':g['check']+groups['daily']}
for a in [dest,prior]:
 m=json.load(open(a/'manifest.json'))
 assert not set(json.load(open(prior/'manifest.json'))['sessions']['check']).intersection(d['session'] for d in m['documents'] if d['group']!='check')
print('counts',sum(len(d[4]) for d in all100),sum(d[6].sum() for d in all100)/8,Counter(supervision(all100)),flush=True)

d,=groups['daily']
def cut(key,sl):
 r,k,x,t,e,v,h=d
 feat[key]=feat[k][sl]
 return (r,key,x[sl],t[sl],[],v[sl],h[sl])
a=cut('first148',slice(0,1184));b=cut('last148',slice(-1184,None))
assert b[3][0]-a[3][-1]>1.5
scenarios={'tail':g['check']+[b]}
result['note']='Matched last 148 seconds, no window overlap, same session. Historical check mixed in for gesture scores.'
run('without',dest/'nodaily.joblib',['tail'])
run('first148',fit_new(positive+[a],'first148'),['tail'])
