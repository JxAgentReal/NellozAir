from pathlib import Path
exec(Path('transitions.py').read_text().split('for fold in range')[0])
src=Path('prepare.py').read_text()
exec(src[:src.index('b.features=both')])
r=json.load(open('motion.json'))
for name in ['baseline','time2']:
    a=np.array(r[name]['cm'])
    print(name,'hits',a.diagonal(),'FP',a.sum(0)-a.diagonal())
thresholds=[s['threshold'] for s in r['time2']['folds']]
print(thresholds)
x,y=transitional(data)
models=fit(x[:,248:],y)
dest='personal-transitions.joblib'
joblib.dump((models,float(np.median(thresholds)),b.names),dest,compress=2)
ms,threshold,order=joblib.load(dest)
doc=json.loads((b.root/(data[0][1]+'.json')).read_text())
with (b.root/doc['stream']).open() as f:
    raw=np.vstack([json.loads(next(f))['samples'] for i in range(192)])
v=both(raw)[:,248:]
assert np.allclose(v,data[0][2][:1,248:])
for m in ms:assert np.isclose(m.predict_proba(v).sum(),1)
print('reload OK',v.shape,threshold)
