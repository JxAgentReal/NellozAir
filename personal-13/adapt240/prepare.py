"""Filter the 13 December focused capture, never edit the originals.
No window from an excluded cue enters even as background or as prior context.
"""
import os,sys,json,hashlib,collections
from pathlib import Path
out=Path(__file__).resolve().parent
root=out.parent
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path[:0]=[str(root/d) for d in ('grip68','frozen67','round80')]
from detector import both, np, joblib
from short import short
from envelope import personal
src=(Path(__file__).resolve().parents[2]/'local/training/gestures13/custom')
session='nelloz-capture-EXAMPLE-f3db'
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
db={};docs=[];clips=[];ordno=0;ends=[];max_clip=0;discard=[]
for nd,d in enumerate(files):
    split='train' if nd<19 or 76<=nd<91 or 103<=nd<116 else 'dev' if nd<24 or 91<=nd<95 or 116<=nd<120 else 'test'
    k=d['run']
    if d['state']!='confirmed':
        discard.append((k,d['state'],len(d['cues'])));continue
    assert (d['hand'],d['sample_hz'],d['channels'])==('right',2048,8)

    stream=src/d['stream'];raw=stream.read_bytes()
    rows=list(map(json.loads,raw.splitlines()))
    seq=np.array([v['sequence'] for v in rows]);clock=np.array([v['band_timestamp_us'] for v in rows])
    # Purge repeated pre-roll and all packets through the last unconfirmed attempt.
    cut=int(np.searchsorted(seq,last,side='right'))
    last=int(seq[-1])
    seq=seq[cut:];clock=clock[cut:];rows=rows[cut:]
    ix={int(n):i for i,n in enumerate(seq)}
    limit=len(seq);ev=[];inf=dict(run=k,stream=stream.name,start_ms=d['started_ms'],raw_sha256=sha(raw),meta_sha256=sha((src/(k+'.json')).read_bytes()),start_count=ordno,observed_gaps=d['observed_gaps'])
    for j,c in enumerate(d['cues']):
        if c['confirmed']:ordno+=1
        reason=None
        if not c['confirmed']:reason='unconfirmed'
        if (k,c['id']) in bad:reason='operator'
        if reason:
            assert j==len(d['cues'])-1
            if 'timing' in c:
                cut=ix[c['timing']['first_sequence']]
            else:
                cut=ix[d['cues'][j-1]['timing']['last_sequence']]+1
            limit=min(limit,cut)
            inf['truncated_before_packet']=int(cut)
            discard.append((k,c['id'],reason));continue
        ts=c['timing'];i=ix[ts['first_sequence']];b=ix[ts['last_sequence']]
        s=ts['first_sample_band_us']/1e6
        off=round((s-clock[i]/1e6)*2048)
        x=np.array([v['samples'] for v in rows[i:b+1]]).reshape(-1,8)[off:off+c['samples']]
        assert 0<=off<16 and x.shape==(5324,8)
        assert np.all(np.diff(seq[i:b+1])==1) and np.all(abs(np.diff(clock[i:b+1])-7812.5)<=2500)
        cl=((x==0)|(x==65535)).mean(0)
        assert np.allclose(cl,c['signal_quality']['clipped_fraction_by_channel'])
        assert cl.max()<=.01 and np.ptp(x,axis=0).min()>0
        max_clip=max(max_clip,float(cl.max()))
        ev.append((s+.8,names.index(c['id'])))
        ends.append((i,b))
        clips.append(dict(run=k,position=ordno,gesture=c['id'],start_us=ts['first_sample_band_us'],last_us=ts['last_sample_band_us'],clip=cl.tolist(),hash=sha(x.astype('<u2').tobytes())))
    assert ends[-1][1]<limit
    clock=clock[:limit];seq=seq[:limit]
    gaps=np.flatnonzero((np.diff(seq)!=1)|(abs(np.diff(clock)-7812.5)>2500))+1
    inf.update(end_count=ordno,gaps=gaps.tolist(),kept_events=len(ev));docs.append(inf)
    assert not len(gaps)
    assert all(seq[-1]<b['first_sequence'] or seq[0]>b['last_sequence'] for b in blocked)
    inf.update(first=int(seq[0]),last=int(seq[-1]),split=split)
    size=limit//16*16
    x=np.array([r['samples'] for r in rows[:size]],dtype='u2').reshape(-1,8)
    t=(clock[191:size:16]+7812.5)/1e6
    key=k+'-0'
    part[split].append(key)
    y=np.full(len(t),13)
    for s,c in ev:
        y[(t>=s)&(t<=s+2.35)]=-1
        pos=(t>=s+.68)&(t<s+1.81)
        assert pos.sum()>=7,(k,c,pos.sum())
        y[pos]=c
    l=both(x)[:,248:];u=short(x)[8:];env=personal(x)[8:]
    assert len(t)==len(l)==len(u)==len(env)
    db[key]=(d['round_number'],key,l,t,ev,np.ones(len(t),bool),np.zeros(len(t),bool),env.astype('f'),u,y)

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
frozen=json.load(open(old/'ppl/splits.json'))
for tag in ['nodaily','transfer']:
    splits[tag]=dict(train=frozen[tag]['train']+list(db),test=frozen[tag]['test'])
for tag,split in splits.items():
 assert set(split['train']).isdisjoint(split['test'])
 print(tag,sum(len(prev[k][4]) for k in split['train']))
(out/'splits.json').write_text(json.dumps(splits,indent=2))
def col(i):return np.concatenate([r[i] for r in prev.values()])
np.savez(out/'personal.npz',ids=list(prev),lens=[len(x[3]) for x in prev.values()],long=col(2).astype('f'),short=col(8).astype('f'),env=col(7),y=col(9),valid=col(5),day=col(6))
