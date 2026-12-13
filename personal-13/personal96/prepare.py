from pathlib import Path
import joblib,json,numpy as np,hashlib
out=Path(__file__).resolve().parent
src=out.parent/'three_stage'
db=joblib.load(src/'cache.joblib')
splits=json.load(open(src/'splits.json'))
splits['nodaily']=json.load(open(src/'nodaily_split.json'))
for tag,sp in splits.items():
    assert not set(sp['train'])&set(sp['test'])
    if tag!='nodaily':assert not set(sp['train_sessions'])&set(sp['test_sessions'])
    print(tag,sum(len(db[k][4]) for k in sp['train']),sum(len(db[k][4]) for k in sp['test']))
ids=list(db)
def stack(i):return np.concatenate([db[k][i] for k in ids])
np.savez(out/'personal.npz',ids=ids,lens=[len(db[k][3]) for k in ids],long=stack(2),short=stack(8),env=stack(7),y=stack(9),valid=stack(5),day=stack(6))
(out/'splits.json').write_text(json.dumps(splits,indent=2))
print('hash',hashlib.file_digest(open(src/'cache.joblib','rb'),'sha256').hexdigest())
