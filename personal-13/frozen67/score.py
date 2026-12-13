"""Frozen 67: single pass on five independent, user-confirmed rounds."""
import sys,json,hashlib,os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
from worker import Frozen,SHA,np
from detector import both

def predict(det,rows):
    clock=np.array([r['band_timestamp_us'] for r in rows])
    gaps=np.flatnonzero((np.diff([r['sequence'] for r in rows])!=1)|(abs(np.diff(clock)-7812.5)>2500))+1
    for ids in np.split(np.arange(len(rows)),gaps):
        if len(ids)<192:continue
        ids=ids[:len(ids)//16*16]
        det.reset()
        x=both(np.asarray([rows[i]['samples'] for i in ids]).reshape(-1,8))[:,248:]
        probs=np.average([m.predict_proba(x) for m in det.params['models']],axis=0,weights=det.params['weights'])
        for q,t in zip(probs,(clock[ids[15::16]][11:]+7812.5)/1e6):
            name=det.decide(q,t)
            if name:yield float(t),name

def score(root):
    docs=[]
    for f in sorted(root.glob('*.json')):
        d=json.loads(f.read_bytes())
        if d.get('state')=='confirmed' and d['role']=='blind67':docs.append(d)
    if not docs:raise ValueError('Keine bestätigten Blindrunden')
    det=Frozen()
    classes=det.params['classes'][:13]
    seen=[(d['round_number'],c['id']) for d in docs for c in d['cues'] if c['confirmed']]
    if len(seen)!=65 or set(seen)!={(r,k) for r in range(1,6) for k in classes}:raise ValueError('Unvollständige Prüfung')
    counts={k:[0,0,5] for k in classes}
    records=[]
    for d in docs:
        raw=(root/d['stream']).read_bytes()
        if len(raw)!=d['committed_bytes']:raise ValueError('Unvollständiger Stream')
        preds=list(predict(det,[json.loads(l) for l in raw.splitlines()]))
        cues=[c for c in d['cues'] if c['confirmed']]
        offset=np.median([c['timing']['clock_offset_us'] for c in cues])/1e6
        targets={c['id']:c['timing']['first_sample_band_us']/1e6+.8 for c in cues}
        omit=[(c['start_ms']/1000-offset,c['end_ms']/1000-offset+1.5) for c in d['cues'] if not c['confirmed']]
        hit=set()
        log=[]
        for t,k in preds:
            if any(a<=t<=b for a,b in omit):result='excluded'
            elif k in targets and k not in hit and 0<=t-targets[k]<=2.125:
                hit.add(k);counts[k][0]+=1;counts[k][2]-=1;result='TP'
            else:counts[k][1]+=1;result='FP'
            log.append([t,k,result])
        records.append(dict(run=d['run'],sha256=hashlib.sha256(raw).hexdigest(),targets=targets,predictions=log,excluded=omit))
    def metrics(tp,fp,fn):
        return dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn))
    report=dict(model=SHA,window_s=[0,2.125],total=metrics(*map(sum,zip(*counts.values()))),
                classes={k:metrics(*v) for k,v in counts.items()},records=records)
    tmp=root/'score.tmp'
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(root/'score.json')
if __name__=='__main__':score(Path(sys.argv[1]))
