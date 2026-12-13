"""Read the same recorded packets as Windows, including process and pipe transport."""
import sys,json,time,struct,subprocess,os
from pathlib import Path
import numpy as np,joblib
d=Path(__file__).resolve().parent
base=d.parent
data=base.parent/'local/training/gestures13/check'
db=joblib.load(base/'three_stage/cache.joblib')
keys=json.load(open(base/'focus220/splits.json'))['current']['test']
expected=json.load(open(d/'diagnostic-selective.json'))['control_day']
names=joblib.load(base/'three_stage/decision.joblib')[0]['classes'][:13]
z=np.load(d/'predictions-full.npz');p=z['p'][z['parts']=='control']
ev=[(a['run'],a['seconds'],names[a['predicted']]) for a in expected['events'] if a['predicted'] is not None and not a.get('everyday')]
seen=[];times=[];diff=[];rowsout=[]
begin=time.perf_counter()
with subprocess.Popen([sys.executable,'-B','-u',str(d/'worker260.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')) as child:
    try:
        assert child.stdout.readline().strip()==b'ready'
        startup=time.perf_counter()-begin
        print('ready',startup,flush=True)
        serial=0
        for key in keys:
            a,b=key.rsplit('-',1)
            meta=json.load(open(data/(a+'.json')))
            rows=list(map(json.loads,(data/meta['stream']).open('rb')))
            seq=np.array([v['sequence'] for v in rows]);clock=np.array([v['band_timestamp_us'] for v in rows])
            ix=[0]+(np.flatnonzero((np.diff(seq)!=1)|(abs(np.diff(clock)-7812.5)>2500))+1).tolist()+[len(rows)]
            part=rows[ix[int(b)]:ix[int(b)+1]]
            raw=np.asarray([r['samples'] for r in part],dtype='<u2')
            serial+=2
            n=0
            for end in range(192,len(part)+1,16):
                t=(part[end-1]['band_timestamp_us']+7812.5)/1e6
                assert abs(t-db[key][3][n])<1e-5
                serial+=1
                packet=struct.pack('<Qd',serial,t)+raw[end-192:end].tobytes()
                assert len(packet)==49168
                tick=time.perf_counter()
                child.stdin.write(packet);child.stdin.flush()
                label,pose,q,*aux=child.stdout.readline().decode().split()
                latency=(time.perf_counter()-tick)*1000
                ixp=len(times)
                guess=list(names)+['everyday']
                assert len(aux)==6
                assert pose==guess[int(p[ixp].argmax())],(ixp,pose,p[ixp])
                diff.append(abs(float(q)-p[ixp].max()))
                times.append(latency)
                rowsout.append([key,t,label,pose,float(q),list(map(float,aux)),latency])
                if label!='-' and db[key][5][n]:seen.append((key,t,label))
                n+=1
            assert n==len(db[key][3])
            print(key,n,len(seen),max(diff),np.percentile(times,[50,95,99]),flush=True)
    finally:
        child.stdin.close()
        child.wait(timeout=12)
assert len(p)==len(times)
assert seen==ev,(len(seen),len(ev),list(set(ev)^set(seen))[:5])
assert max(diff)<2e-6,max(diff)
(d/'worker-ticks.json').write_text(json.dumps(rowsout))
r=dict(windows=len(times),events=seen,parity=True,max_error=max(diff),startup_s=startup,compute_ms_p50_p95_p99_max=np.percentile(times,[50,95,99,100]).tolist(),over125ms=sum(v>125 for v in times))
(d/'verification.json').write_text(json.dumps(r,indent=2))
print({k:v for k,v in r.items() if k!='events'})
