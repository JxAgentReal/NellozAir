"""One example per openly labeled trial. No testing-group hidden labels guessed."""
from pathlib import Path
import zlib,os,hashlib,json,concurrent.futures as cf
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
here=Path(__file__).resolve().parent
cache=here.parents[1]/'NellozAir-FastPath/.fastpath'
labels=['noGesture','fist','open','pinch','waveIn','waveOut']
def featurize(x):
    x=x-x.mean(1,keepdims=True)
    s=np.log1p(np.std(x,1))
    v=np.log1p(np.std(np.diff(x,axis=1),1))
    bands=np.log1p(np.abs(np.fft.rfft(x,axis=1)[:,1:]).reshape(len(x),5,16,8).mean(2))
    t=np.log1p(x.reshape(len(x),5,32,8).std(2))
    z=x/(1+x.std(1,keepdims=True))
    c=(z.transpose(0,2,1)@z/160)[:,*np.triu_indices(8,1)]
    return np.c_[s,s-s.mean(1,keepdims=True),v,v-s,c,t.std(1),t.max(1),np.diff(t,axis=1).mean(1),bands.reshape(len(x),-1)]
def convert(p):
    split,user=p.stem.split('-')
    blob=p.read_bytes()
    doc=json.loads(zlib.decompress(blob,-15))
    assert int(doc['generalInfo']['samplingFrequencyInHertz'])==200
    rows=[];names=[];missing=0
    for part in ('trainingSamples','testingSamples'):
        for r in doc[part].values():
            if r.get('gestureName') not in labels:
                missing+=1;continue
            length=min(len(r['emg']['ch'+str(k)]) for k in range(1,9))
            if length<160:missing+=1;continue
            if os.environ.get('EPN_PEAK')=='1':
                # Offline, label-free localization in a trial. Never for a streaming metric.
                arr=np.array([r['emg']['ch'+str(k)][:length] for k in range(1,9)],dtype='f')
                act=np.log1p(np.abs(np.diff(arr,axis=1))).mean(0)
                area=np.cumsum(np.r_[0.,act])
                start=int(np.argmax(area[159:]-area[:-159]))
            else:
                start=min(max(0,int(r['startPointforGestureExecution'])+30),length-160)
            rows.append([r['emg']['ch'+str(k)][start:start+160] for k in range(1,9)])
            names.append(labels.index(r['gestureName']))
    x=featurize(np.asarray(rows,dtype='f').transpose(0,2,1))
    if os.environ.get('EPN_DIR')=='epn_gate':
        import sys
        sys.path.insert(0,str(here.parent/'round80'))
        from envelope import external
        x=external(np.asarray(rows,dtype='f').transpose(0,2,1)[:,30:130])
    np.savez(here/os.environ.get('EPN_DIR','epn')/(p.stem+'.npz'),x=x.astype('f'),y=names)
    return dict(name=p.stem,sha=hashlib.sha256(blob).hexdigest(),labeled=len(names),excluded=missing,counts=np.bincount(names).tolist())
if __name__=='__main__':
    files=sorted((cache/'emg-public/epn').glob('*.deflate'))
    (here/os.environ.get('EPN_DIR','epn')).mkdir(exist_ok=True)
    manifest=[]
    with cf.ProcessPoolExecutor(3) as pool:
        for i,v in enumerate(pool.map(convert,files)):
            manifest.append(v)
            if i%100==0:print(i,v['counts'],flush=True)
    (here/(os.environ.get('EPN_DIR','epn')+'_manifest.json')).write_text(json.dumps(manifest,indent=2))
    print(len(manifest),sum(r['labeled'] for r in manifest))
