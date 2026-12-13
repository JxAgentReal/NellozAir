from pathlib import Path
import os,json,sys,hashlib,collections
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,'../refine')
from detector import both,np,joblib
root=Path(sys.argv[1]).parent/'continuation'
classes=joblib.load('../refine/adaptive.joblib')['classes']
seen=set();manifest=[];data=[];daily={};sessions={};breaks=[]
cache=Path('gestures.joblib').exists() and Path('manifest.json').exists()
if cache:
    prior=json.loads(Path('manifest.json').read_text())
    checksums={m['file']:m['sha256'] for m in prior['files']}
    breaks=prior['breaks']
def features(rows,key,rnd,events=(),omit=(),rest=False):
    seq=np.array([a['sequence'] for a in rows])
    clock=np.array([a['band_timestamp_us'] for a in rows])
    gaps=np.flatnonzero((np.diff(seq)!=1)|(abs(np.diff(clock)-7812.5)>2500))+1
    if len(gaps):breaks.append((key,gaps.tolist()))
    matched=[]
    for j,ids in enumerate(np.split(np.arange(len(rows)),gaps)):
        n=len(ids)//16
        if n<12:continue
        idx=ids[:16*n]
        x=np.asarray([rows[i]['samples'] for i in idx]).reshape(-1,8)
        f=both(x)[:,248:]
        t=(clock[idx[15::16]][11:]+7812.5)/1e6
        valid=np.ones(len(t),bool)
        for start,end in omit:valid&=(t<start)|(t>end+1.5)
        acts=[(a,k) for a,k in events if t[0]<=a+1.59<=t[-1]+.125]
        matched+=acts
        data.append((rnd,key+'-'+str(j),f,t,acts,valid,np.full(len(t),rest,bool)))
    assert sorted(matched)==sorted(events),(key,matched,events)
def readrows(path):
    with path.open('rb') as raw:return [json.loads(l) for l in raw]
for f in sorted(root.glob('*.json')):
    doc=json.loads(f.read_text())
    if doc['state']!='confirmed':continue
    rnd=doc['round_number'];session=doc['capture_session'];path=root/doc['stream']
    tag=doc['label_source'];events=[];omit=[]
    meta=dict(file=f.name,session=session,round=rnd,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),type=tag,events=events)
    manifest.append(meta)
    if tag=='studio_everyday_block':
        daily.setdefault(session,[]).append((doc['started_ms'],rnd,path))
        continue
    sessions.setdefault(session,set()).add(rnd)
    offset=np.median([c['timing']['clock_offset_us'] for c in doc['cues'] if c['confirmed']])/1e6
    for c in doc['cues']:
        if not c['confirmed']:
            omit.append((c['start_ms']/1000-offset,c['end_ms']/1000-offset))
            continue
        k=classes.index(c['id'])
        assert (rnd,k) not in seen
        seen.add((rnd,k))
        events.append((c['timing']['first_sample_band_us']/1e6+.8,k))
    if cache:assert checksums[f.name]==meta['sha256']
    else:features(readrows(path),f.stem,rnd,events,omit)
assert seen=={(r,k) for r in range(21,61) for k in range(13)}
assert sorted(sorted(v) for v in sessions.values())==[list(range(21,56)),list(range(56,61))]
if not cache:joblib.dump(data,'gestures.joblib')
print('valid gestures',len(seen),'gaps',breaks,flush=True)
data=[]
for session,segments in daily.items():
    rows={}
    for stamp,rnd,path in sorted(segments):
        for row in readrows(path):
            n=row['sequence']
            if n in rows:assert rows[n]==row
            rows[n]=row
    print('daily',session[-6:],len(segments),len(rows)/128)
    features(list(rows.values()),session, max(sessions[session]),rest=True)
count=sum(map(len,daily.values()))
Path('manifest.json').write_text(json.dumps(dict(files=manifest,breaks=breaks,segments=count),indent=2))
joblib.dump(data,'daily.joblib')
