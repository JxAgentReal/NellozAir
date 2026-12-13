"""Only accepted studio cues. Keep evaluation-only sessions separate. No writes in data folders."""
import json,sys,hashlib,collections,os
from pathlib import Path
out=Path(__file__).resolve().parent
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path[:0]=[str(out.parent/p) for p in ('grip68','frozen67')]
from detector import both,np,joblib
from short import short
root=(Path(__file__).resolve().parents[2]/'local/training/gestures13/train').parent
names=json.load(open(out.parent/'round60/results.json'))['classes']
past=set(sum(json.load(open(out.parent/'grip68/split.json')).values(),[]))
docs=[];sf={};groups=collections.defaultdict(list);sessions=collections.defaultdict(set)
seen=set(); intervals=collections.defaultdict(list);accepted=[];daily=collections.defaultdict(dict)
def features(rows,key,group,r,events,omit,rest=False):
    seq=np.array([v['sequence'] for v in rows])
    clock=np.array([v['band_timestamp_us'] for v in rows])
    gaps=np.flatnonzero((np.diff(seq)!=1)|(abs(np.diff(clock)-7812.5)>2500))+1
    found=[]
    for j,ids in enumerate(np.split(np.arange(len(rows)),gaps)):
        ids=ids[:len(ids)//16*16]
        if len(ids)<192:continue
        X=np.array([rows[i]['samples'] for i in ids],dtype='u2').reshape(-1,8)
        f=both(X)[:,248:]; t=(clock[ids[15::16]][11:]+7812.5)/1e6
        valid=np.ones(len(t),bool)
        for start,end in omit:valid&=(t<start)|(t>end+1.5)
        acts=[(s,k) for s,k in events if t[0]<=s+1.59<=t[-1]+.125]
        found.extend(acts)
        for s,k in acts:
            assert np.any(valid&(t>=s+.68)&(t<s+1.81)), (s,key)
        ident=key+'-'+str(j)
        sf[ident]=short(X)[8:]
        assert len(t)==len(f)==len(sf[ident])
        groups[group].append((r,ident,f,t,acts,valid,np.full(len(t),rest,bool)))
    assert sorted(found)==sorted(events),(key,found,events)
    return gaps.tolist()
def sha(b):return hashlib.sha256(b).hexdigest()
for area in ('continuation','custom'):
    for path in sorted((root/area).glob('*.json')):
        b=path.read_bytes();doc=json.loads(b)
        if doc.get('state')!='confirmed':continue
        r=doc['round_number'];session=doc['capture_session']
        if area=='check':
            if session in past or r>11:continue
            group='check'
        else:
            if area=='continuation' and not 81<=r<=100:continue
            group=area
            if doc['label_source']=='studio_everyday_block':group='last5'
        assert session not in past
        sessions[group].add(session)
        assert doc['channels']==8 and doc['sample_hz']==2048
        stream=path.parent/doc['stream'];raw=stream.read_bytes()
        rows=[json.loads(line) for line in raw.splitlines()]
        info=dict(name=path.name,group=group,session=session,round=r,metadata_sha256=sha(b),raw_sha256=sha(raw),stream=stream.name)
        docs.append(info)
        if doc['label_source']=='studio_everyday_block':
            info['daily']=True
            for v in rows:
                n=v['sequence'];assert daily[session].setdefault(n,v)==v
            continue
        events=[];omit=[]
        offset=np.median([c['timing']['clock_offset_us'] for c in doc['cues'] if c['confirmed']])/1e6
        frames={row['sequence']:i for i,row in enumerate(rows)}
        for c in doc['cues']:
            if c['id']=='little-tap' and path.stem.startswith('59377374'):
                info['excluded']=c['id'];omit.append((c['start_ms']/1000-offset,c['end_ms']/1000-offset));continue
            if not c['confirmed']:
                omit.append((c['start_ms']/1000-offset,c['end_ms']/1000-offset))
                continue
            k=names.index(c['id']);ts=c['timing'];s=ts['first_sample_band_us']/1e6
            assert k<13 and (area=='custom' or (area,r,k) not in seen)
            seen.add((area,r,k))
            i=frames[ts['first_sequence']];j=frames[ts['last_sequence']]
            off=round((s-rows[i]['band_timestamp_us']/1e6)*2048)
            assert 0<=off<16 and all(rows[l]['sequence']==rows[i]['sequence']+l-i for l in range(i,j+1))
            a=np.array([row['samples'] for row in rows[i:j+1]]).reshape(-1,8)[off:off+c['samples']]
            assert len(a)==5324
            cl=((a==0)|(a==65535)).mean(0)
            assert np.allclose(cl,c['signal_quality']['clipped_fraction_by_channel'])
            accepted.append(dict(group=group,run=path.stem,round=r,gesture=names[k],clip=cl.tolist()))
            intervals[session].append((s,s+len(a)/2048))
            events.append((s+.8,k))
        info['breaks']=features(rows,path.stem,group,r,events,omit)
for session,v in daily.items():
    rows=[v[n] for n in sorted(v)]
    gaps=features(rows,session,'daily',100,[],[],True)
    print('daily',session[-5:],len(rows)/128,'gaps',len(gaps))
for key,times in intervals.items():
    times.sort()
    assert all(hi<=lo for (_,hi),(lo,_) in zip(times,times[1:]))
assert sum('excluded' in d for d in docs)==1
assert len({d['raw_sha256'] for d in docs})==len(docs)
assert sum(d.get('daily',False) for d in docs)==20
assert {x for x in seen if x[0]=='continuation'}=={('continuation',r,k) for r in range(81,101) for k in range(13)}
for key,ds in groups.items():
    print(key,len(sessions[key]),sum(len(d[4]) for d in ds),sum(d[5].sum() for d in ds)/8)
joblib.dump((dict(groups),sf),out/'features.joblib')
(out/'manifest.json').write_text(json.dumps(dict(documents=docs,clips=accepted,sessions={k:sorted(v) for k,v in sessions.items()},excluded_previous=list(sorted(past))),indent=2))
