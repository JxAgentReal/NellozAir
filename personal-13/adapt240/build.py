from pathlib import Path
src=Path(__file__).resolve().parent
s=(src.parent/'focus220/prepare.py').read_text(encoding='utf8')
s=s[:s.index('session=')]+"""session='nelloz-capture-EXAMPLE-f3db'
names=json.load(open(root/'round60/results.json'))['classes']
old=root/'focus220'
sp=json.load(open(old/'splits.json'))
sha=lambda b:hashlib.sha256(b).hexdigest()
files=[json.loads(f.read_bytes()) for f in src.glob('*.json') if len(f.stem)==32]
files=sorted([d for d in files if d.get('capture_session')==session and d['state']=='confirmed' and d['started_ms']<=1797163609313],key=lambda d:d['started_ms'])
assert len(files)==128
bad={('afc6f592861941509a86e8351e019917','two'),('d025aafe0d5440179bad922aaa9fa1a8','middle-snap')}
blocked=[c['timing'] for d in files for c in d['cues'] if (d['run'],c['id']) in bad]
assert len(blocked)==2
part={'train':[],'dev':[],'test':[]}
last=0
"""+s[s.index('db={};docs='):s.index("assert ordno==len(clips)")]
s=s.replace('for d in files:\n    k=', '''for nd,d in enumerate(files):
    split='train' if nd<19 or 76<=nd<91 or 103<=nd<116 else 'dev' if nd<24 or 91<=nd<95 or 116<=nd<120 else 'test'
    k=''').replace('    assert d[\'round_number\']==ordno+1','')
s=s.replace("    ix={int", """    # Purge repeated pre-roll and all packets through the last unconfirmed attempt.
    cut=int(np.searchsorted(seq,last,side='right'))
    last=int(seq[-1])
    seq=seq[cut:];clock=clock[cut:];rows=rows[cut:]
    ix={int""")
s=s.replace('        if reason:', """        if (k,c['id']) in bad:reason='operator'
        if reason:""")
s=s.replace('    size=limit//16*16',"""    assert all(seq[-1]<b['first_sequence'] or seq[0]>b['last_sequence'] for b in blocked)
    inf.update(first=int(seq[0]),last=int(seq[-1]),split=split)
    size=limit//16*16""").replace('    y=np.full','    part[split].append(key)\n    y=np.full')
s+="""
assert ordno==765 and len(clips)==763 and len(set(c['hash'] for c in clips))==763
assert all(x['last']<y['first'] for x,y in zip(docs,docs[1:]))
print('new',len(clips),'max clipping',max_clip,'dropped',discard)
for tag,ids in part.items():print(tag,collections.Counter(names[c] for k in ids for s,c in db[k][4]))
manifest=dict(session=session,previous_exclusions=json.load(open(old/'manifest.json'))['discard'],discard=discard,docs=docs,clips=clips,max_clip=max_clip,partition=part)
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
joblib.dump(db,out/'focus.joblib')
prev=joblib.load(root/'three_stage/cache.joblib')
for r in ['focus120','focus220']:prev.update(joblib.load(root/r/'focus.joblib'))
assert set(prev).isdisjoint(db)
prev.update(db)
prior=sp['current']
tests=part['dev']+part['test']+prior['test']
splits={'pilot':dict(train=prior['train']+part['train'],test=tests),'full':dict(train=prior['train']+list(db),test=prior['test'])}
for tag,split in splits.items():
 assert set(split['train']).isdisjoint(split['test'])
 print(tag,sum(len(prev[k][4]) for k in split['train']))
(out/'splits.json').write_text(json.dumps(splits,indent=2))
def col(i):return np.concatenate([r[i] for r in prev.values()])
np.savez(out/'personal.npz',ids=list(prev),lens=[len(x[3]) for x in prev.values()],long=col(2).astype('f'),short=col(8).astype('f'),env=col(7),y=col(9),valid=col(5),day=col(6))
"""
(src/'prepare.py').write_text(s,encoding='utf8')
a=(src.parent/'focus220/motion_train.py').read_text().replace("src/'ppl/splits.json'","src/'splits.json'").replace('from motion_features','sys.path.insert(0,str(src.parent/"focus220"))\nfrom motion_features')
(src/'motion.py').write_text(a,encoding='utf8')
a=(src.parent/'focus220/refit.py').read_text().replace("if tag=='current':","if True:").replace("out/f'current_net","out/f'{tag}_net").replace("out/f'head","out/f'{tag}-head")
(src/'train.py').write_text(a,encoding='utf8')
