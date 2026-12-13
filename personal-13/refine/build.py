from pathlib import Path
src=Path(__file__).resolve().parents[1]/'update28/run.py'
exec(src.read_text().split("report={'names'")[0])
held=set(json.load(open('../update28/report.json'))['held_out'])
dev=[d for d in data if d[1] not in held]
test=[d for d in data if d[1] in held]
assert len(test)==2 and sum(len(d[4]) for d in dev)==350
joblib.dump((dev,test),'data.joblib')
print('features',len(dev),len(test))
