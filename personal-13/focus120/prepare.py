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
session='nelloz-capture-EXAMPLE-5b2f'
bad='78edf6b9781742469a8726ec91452b3e'
warm='a24d94ea11ad4e79aab60edada8fe3d7'
names=json.load(open(root/'round60/results.json'))['classes']
old=root/'personal96'
sp=json.load(open(old/'splits.json'))
sha=lambda b:hashlib.sha256(b).hexdigest()
files=[]
for f in src.glob('*.json'):
    if len(f.stem)!=32:continue
    a=json.loads(f.read_bytes())
    if a.get('capture_session')==session and a['started_ms']<=1797148905000:files.append(a)
files.sort(key=lambda d:d['started_ms'])
assert files[0]['run']==warm
print('last',files[-1]['run'],files[-1]['started_ms'])
assert files[-1]['run'].startswith('60a56dc')
db={};docs=[];clips=[];ordno=0;ends=[];max_clip=0;discard=[]
for d in files:
    k=d['run']
    if d['state']!='confirmed':
        discard.append((k,d['state'],len(d['cues'])));continue
    assert (d['hand'],d['sample_hz'],d['channels'])==('right',2048,8)
    if k!=warm:assert d['round_number']==ordno+1
    stream=src/d['stream'];raw=stream.read_bytes()
    rows=list(map(json.loads,raw.splitlines()))
    seq=np.array([v['sequence'] for v in rows]);clock=np.array([v['band_timestamp_us'] for v in rows])
    ix={int(n):i for i,n in enumerate(seq)}
    limit=len(seq);ev=[];inf=dict(run=k,stream=stream.name,start_ms=d['started_ms'],raw_sha256=sha(raw),meta_sha256=sha((src/(k+'.json')).read_bytes()),start_count=ordno,observed_gaps=d['observed_gaps'])
    for j,c in enumerate(d['cues']):
        if k!=warm and c['confirmed']:ordno+=1
        reason=None
        if not c['confirmed']:reason='unconfirmed'
        if k==bad and j==len(d['cues'])-1:
            assert ordno==114 and c['id']=='ring-tap'
            reason='operator marked final cue in block ending at 114'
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
        clips.append(dict(run=k,position=ordno if k!=warm else None,gesture=c['id'],start_us=ts['first_sample_band_us'],last_us=ts['last_sample_band_us'],clip=cl.tolist(),hash=sha(x.astype('<u2').tobytes())))
    assert ends[-1][1]<limit
    clock=clock[:limit];seq=seq[:limit]
    gaps=np.flatnonzero((np.diff(seq)!=1)|(abs(np.diff(clock)-7812.5)>2500))+1
    inf.update(end_count=ordno,gaps=gaps.tolist(),kept_events=len(ev));docs.append(inf)
    if len(gaps):
        assert k==warm and len(gaps)==1 and gaps[-1]<ix[d['cues'][0]['timing']['first_sequence']]
        skip=int(gaps[-1])
        rows=rows[skip:];clock=clock[skip:];limit-=skip
        inf['trim_start']=skip
    size=limit//16*16
    x=np.array([r['samples'] for r in rows[:size]],dtype='u2').reshape(-1,8)
    t=(clock[191:size:16]+7812.5)/1e6
    key=k+'-0'
    y=np.full(len(t),13)
    for s,c in ev:
        y[(t>=s)&(t<=s+2.35)]=-1
        pos=(t>=s+.68)&(t<s+1.81)
        assert pos.sum()>=7,(k,c,pos.sum())
        y[pos]=c
    l=both(x)[:,248:];u=short(x)[8:];env=personal(x)[8:]
    assert len(t)==len(l)==len(u)==len(env)
    db[key]=(d['round_number'],key,l,t,ev,np.ones(len(t),bool),np.zeros(len(t),bool),env.astype('f'),u,y)
assert ordno==120 and len(clips)==123
assert len(set(c['hash'] for c in clips))==len(clips)
assert all(x['last_us']<y['start_us'] for x,y in zip(clips,clips[1:]))
assert len(set(r['raw_sha256'] for r in docs))==len(docs)
distribution=collections.Counter(c['gesture'] for c in clips)
print('retained',len(clips),distribution,'max clipping',max_clip,'dropped',discard)
manifest=dict(session=session,plan=120,kept_plan=119,kept_restart=4,discard=discard,counts=distribution,docs=docs,clips=clips,max_clip=max_clip)
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
joblib.dump(db,out/'focus.joblib')
prev=joblib.load(root/'three_stage/cache.joblib')
assert set(prev).isdisjoint(db)
assert all(session not in r.get('train_sessions',[])+r.get('test_sessions',[]) for r in sp.values())
for tag in list(sp):
    p=sp[tag]
    p['train']+=list(db)
    p.setdefault('extra_training_sessions',[]).append(session)
    assert set(p['train']).isdisjoint(p['test'])
early=[d['run']+'-0' for d in docs if d['end_count']<=70]
later=[k for k in db if k not in early]
sp['within']=dict(train=list(json.load(open(old/'splits.json'))['current']['train'])+early,test=later,note='same wearing session, later complete runs, not independent')
assert not set(early)&set(later)
(out/'splits.json').write_text(json.dumps(sp,indent=2))
prev.update(db)
def col(i):return np.concatenate([r[i] for r in prev.values()])
np.savez(out/'personal.npz',ids=list(prev),lens=[len(x[3]) for x in prev.values()],long=col(2).astype('f'),short=col(8).astype('f'),env=col(7),y=col(9),valid=col(5),day=col(6))
print('prepared',len(db),len(early),len(later))
