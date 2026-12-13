"""Create local model archive. No personal training files or evaluation data are included."""
from pathlib import Path
import json,zipfile,hashlib
here=Path(__file__).resolve().parent
cache=here.parents[1]/'NellozAir-FastPath/.fastpath'
out=here/'Nelloz-Public-Only.zip'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
direct=['epn_peak','grab','ozdemir','meta','put']
paths=[here/(n+'.joblib') for n in direct+['background']]+[here/'pose193.pt',here/'pose_scores.json',here/'pose.py',here/'epn.py',here/'public_model.py',here.parent/'round80/envelope.py',cache/'emg2pose-teacher/model.safetensors',cache/'emg2pose-teacher/reference/LICENSE']
public={key:json.load(open(here/(key+'.json'))) for key in direct}
bg=json.load(open(here/'background.json'))
manifest=dict(format=1,mode='offline research, multi-head, public-only. No known cross-dataset identity linkage. No personal fine-tuning.',heads={k:dict(labels=d['classes'],source_ids=d['people'],examples=d['examples']) for k,d in public.items()},
    pose=dict(source_ids=193,examples=5099275,input='7 x 20 predicted joint angles',proxy=True,reference='vemg2pose, causal, 8 interpolated to 16'),
    background=bg,sources={
    'pose':'https://github.com/facebookresearch/emg2pose','epn_peak':'https://zenodo.org/records/4421500','meta':'https://github.com/facebookresearch/generic-neuromotor-interface',
    'put':'https://www.mdpi.com/1424-8220/19/16/3548','grab':'https://physionet.org/content/grabmyo/1.1.0/','ozdemir':'https://www.nemar.org/dataset/nm001228'},
    license_note='Local research. Per-source terms apply. See emg2pose LICENSE, CC BY-NC-SA 4.0. Not a commercial redistribution license.',
    hashes={p.name:sha(p) for p in paths})
manifest['source_specific_ids']=sum(d['people'] for d in public.values())+193+sum(bg['persons'].values())
assert manifest['source_specific_ids']==1122
(here/'bundle.json').write_text(json.dumps(manifest,indent=2))
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_STORED) as z:
    for p in paths+[here/'bundle.json']:z.write(p,p.name)
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    for k,h in manifest['hashes'].items():assert hashlib.sha256(z.read(k)).hexdigest()==h
(here/'bundle.sha256').write_text(sha(out))
print(manifest['source_specific_ids'],out.stat().st_size,sha(out))
