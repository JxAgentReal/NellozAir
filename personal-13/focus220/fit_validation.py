from pathlib import Path
import sys,json
work=Path(__file__).resolve().parent
params=json.loads((work/'splits.json').read_text())
dev=json.loads((work.parent/'focus120'/'splits.json').read_text())['dev']
extras=[v['run']+'-0' for v in json.loads((work/'manifest.json').read_text())['docs']]
dev['train']+=extras
assert not set(dev['train'])&set(dev['test'])
assert set(dev['train']+dev['test'])==set(params['transfer']['train'])
params['dev']=dev
out=work/'ppl'
out.mkdir(exist_ok=True)
(out/'splits.json').write_text(json.dumps(params,indent=2))
sys.path.insert(0,str(work.parent/'personal96'))
import train
train.out=work
a,x=train.dataset()
train.out=out
for kind,seed in [(0,551),(1,552),(1,553)]:
    train.fit('dev',kind,seed,a,x)
