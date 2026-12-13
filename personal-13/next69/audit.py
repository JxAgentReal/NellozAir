"""Audit fresh studio prompts at their original sample boundaries. No writes in recording folders."""
from pathlib import Path
import sys, json, os, hashlib, collections
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, joblib
out=Path(__file__).resolve().parent
sys.path[:0]=[str(out.parent/p) for p in ('grip68','frozen67')]+[str(out.parents[1]/'studio')]
from studio_semg import BandCapture
from detector import both
from short import short
root=(Path(__file__).resolve().parents[2]/'local/training/gestures13/train').parent/'continuation'
def sha(b):return hashlib.sha256(b).hexdigest()
labels=json.load(open(out.parent/'round60/results.json'))['classes']
past=set(sum(json.load(open(out.parent/'grip68/split.json')).values(),[]))
fresh='nelloz-capture-EXAMPLE-0474'
followup=len(sys.argv)>1 and sys.argv[1]=='followup'
prior=json.loads((out/'quality.json').read_text()) if (out/'quality.json').exists() else None
if followup:
    past.update(d['session'] for d in prior['documents'])
    limit=int(sys.argv[2])
docs=[];clips=[];ds=[];sf={};used=set();sessions=set();hist=[];windows={};seen=set();shared=0
for f in sorted(root.glob('*.json'),key=lambda f:f.stat().st_mtime):
    b=f.read_bytes();doc=json.loads(b);r=doc['round_number']
    if doc['label_source']=='studio_everyday_block':continue
    if r<61:
        if doc['state']=='confirmed':
            hist.extend([c['signal_quality']['clipped_fraction_by_channel'] for c in doc['cues'] if c['confirmed']])
        continue
    if followup:
        if doc['capture_session']!=fresh or r>limit or doc['state']=='draft':continue
    elif r>65 or (prior and doc['run'] not in {d['run'] for d in prior['documents']}):continue
    session=doc['capture_session']; sessions.add(session)
    assert session not in past
    raw=(root/doc['stream']).read_bytes()
    rows=[json.loads(line) for line in raw.splitlines()]
    frames=[(a['sequence'],a['band_timestamp_us'],a['host_received_unix_ms'],a['samples']) for a in rows]
    seq=np.array([a[0] for a in frames]);clock=np.array([a[1] for a in frames])
    gaps=np.flatnonzero((np.diff(seq)!=1)|(abs(np.diff(clock)-7812.5)>2500))+1
    key=doc['run']
    docs.append(dict(file=f.name,state=doc['state'],run=key,session=session,round=r,metadata_sha256=sha(b),
        stream=doc['stream'],stream_sha256=sha(raw),frames=len(rows),breaks=gaps.tolist()))
    events=[];omit=[]
    for c in doc['cues']:
        good=doc['state']=='confirmed' and c.get('confirmed',False)
        name=c['id'];k=labels.index(name)
        if not good and not c.get('invalid'):
            off=np.median([a[2]*1000-a[1] for a in frames])/1e6
            omit.append((c['start_ms']/1000-off,c['end_ms']/1000-off))
            continue
        record=dict(run=key,round=r,gesture=name,accepted=good,reason=c.get('invalid'),session=session)
        clips.append(record)
        try:a,timing=BandCapture.slice(frames,c['start_ms'],5324,timing=True)
        except ValueError as ex:
            if good:raise
            record['error']=str(ex)
            offset=np.median([a[2]*1000-a[1] for a in frames])/1e6
            omit.append((c['start_ms']/1000-offset,c['end_ms']/1000-offset))
            continue
        if good:
            target=c['timing']
            record['reslice_shift_us']=timing['first_sample_band_us']-target['first_sample_band_us']
            first=int(np.where(seq==target['first_sequence'])[0][0])
            off=round((target['first_sample_band_us']-clock[first])*2048/1e6)
            assert 0<=off<16
            a=np.array([v[3] for v in frames[first:first+334]]).reshape(-1,8)[off:off+5324]
            assert len(a)==5324
            timing=target
        a=np.array(a,dtype='i4')
        cl=(a==0)|(a==65535); n=cl.sum(0)
        record.update(clip_counts=n.tolist(),clip_fraction=(n/len(a)).tolist(),pre_cue_counts=cl[:1638].sum(0).tolist(),
            activity_median_diff=np.median(abs(np.diff(a[1638:],axis=0)),axis=0).tolist(),
            pre_median_diff=np.median(abs(np.diff(a[:1638],axis=0)),axis=0).tolist(),
            longest_clip=[max([0]+[int(hi-lo) for lo,hi in np.flatnonzero(np.diff(np.r_[False,v,False])).reshape(-1,2)]) for v in cl.T],
            timing=timing)
        start=timing['first_sample_band_us']/1e6
        if not good:omit.append((start,start+2.6));continue
        assert np.allclose(n/len(a),c['signal_quality']['clipped_fraction_by_channel'])
        assert timing['first_sample_band_us']==c['timing']['first_sample_band_us']
        assert (r,k) not in used
        used.add((r,k));events.append((start+.8,k))
        region={(session,i) for i in range(timing['first_sequence'],timing['last_sequence']+1)}
        assert not region.intersection(seen)
        seen.update(region)
    if not events:continue
    matched=[]
    for part,ids in enumerate(np.split(np.arange(len(rows)),gaps)):
        idx=ids[:len(ids)//16*16]
        if len(idx)<192:continue
        x=np.asarray([frames[i][3] for i in idx],dtype='u2').reshape(-1,8)
        t=(clock[idx[15::16]][11:]+7812.5)/1e6
        valid=np.ones(len(t),bool)
        for start,end in omit:valid&=(t<start)|(t>end+1.5)
        for i,j in enumerate(idx[15::16][11:]):
            if (session,seq[j]) in windows:valid[i]=False;shared+=1
            windows[session,seq[j]]=True
        acts=[(a,k) for a,k in events if t[0]<=a+1.59<=t[-1]+.125]
        matched+=acts
        ident=key+'-'+str(part); long=both(x)[:,248:]; sf[ident]=short(x)[8:]
        assert len(t)==len(long)==len(sf[ident])
        ds.append((r,ident,long,t,acts,valid,np.zeros(len(t),bool)))
    assert sorted(matched)==sorted(events),(key,matched,events)
def summary(rows):
    a=np.array([v['clip_counts'] for v in rows if 'clip_counts' in v])
    b=np.array([v['pre_cue_counts'] for v in rows if 'clip_counts' in v])
    return dict(n=len(rows),measured=len(a),clipped_samples=a.sum(0).tolist(),pre_clipped=b.sum(0).tolist(),
        affected=(a>0).sum(0).tolist(),over_limit=(a>53.24).sum(0).tolist(),max_pct=(a.max(0)/53.24).tolist(),
        labels=dict(collections.Counter(v['gesture'] for v in rows)))
meta=dict(accepted=summary([v for v in clips if v['accepted']]),excluded=summary([v for v in clips if not v['accepted']]),
        historical=dict(n=len(hist),affected=(np.array(hist)>0).sum(0).tolist(),avg_pct=(np.mean(hist,axis=0)*100).tolist()),
        sessions=len(sessions),breaks=sum(len(v['breaks']) for v in docs),dedup_windows=shared,confirmed_overlap=0)
print(json.dumps(meta))
if followup:
    assert len(used)==(limit-65)*13+1
    assert (65,9) in used
    prefix='future' if limit==68 else 'through'+str(limit)
    (out/(prefix+'-quality.json')).write_text(json.dumps(dict(summary=meta,documents=docs,clips=clips,limit=limit),indent=2))
    joblib.dump((ds,sf),out/(prefix+'.joblib'))
else:
    assert len(used)==64
    if not prior:
        (out/'quality.json').write_text(json.dumps(dict(summary=meta,documents=docs,clips=clips),indent=2))
    else:
        # A previous draft may have been closed since the initial audit. Check identical raw bytes.
        assert {d['stream_sha256'] for d in docs}=={d['stream_sha256'] for d in prior['documents']}
    joblib.dump((ds,sf),out/'new.joblib')
