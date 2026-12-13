"""Additional same-session stress test on historical nodaily checkpoint. No daily training on the final block."""
from context import *
db=joblib.load(here/'cache.joblib')
sp=json.load(open(here/'splits.json'))['current']
prior=json.load(open(root/'round100/scores.json'))['models']['nodaily']
base=np.load(root/'round100/nodaily-challenge.npz')
assert prior['sha256']==sha(root/'round100/nodaily.joblib')
day=[k for k in sp['train'] if k not in prior['keys']]
assert len(day)==1 and db[day[0]][6].all()
assert all(not db[k][6].any() for k in sp['test'])
m=dict(train=prior['keys'],test=sp['test']+day,model='round100/nodaily',sha256=prior['sha256'],session_overlap=True)
assert set(m['train']).isdisjoint(m['test'])
assert np.array_equal(base['stream'],np.concatenate([np.repeat(k,len(db[k][3])) for k in m['test']]))
assert np.allclose(base['t'],np.concatenate([db[k][3] for k in m['test']]))
np.save(here/'nodaily.npy',base['candidate'])
(here/'nodaily_split.json').write_text(json.dumps(m,indent=2))
train(db,m,'nodaily')
fit_context(db,m,'nodaily')
