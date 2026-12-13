"""One repeated sequence for each of the 44 people. EMG and verified labels only, no video."""
import os,subprocess,hashlib,zipfile,time,concurrent.futures as cf,json,sys
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
here=Path(__file__).resolve().parent
p=here/'put'
fast='--backfill' in sys.argv
if fast:
    os.environ['POLARS_MAX_THREADS']='2'
    sys.path.insert(0,str(here/'deps'))
    import polars as pl
base='https://chmura.put.poznan.pl/s/45NY5snj0U4tgQz/download?path=%2FData-CSV&files='
def process(name):
    target=p/(name+'.npz')
    if target.exists():return name
    f=p/(name+'.zip')
    if fast and f.exists():return name
    if not f.exists() or not zipfile.is_zipfile(f):
        subprocess.run(['curl.exe','--retry','2','--max-time','120','-fsSL',base+name+'.zip','-o',str(f)],check=True)
    with zipfile.ZipFile(f) as z:
        with z.open(name+'.csv') as stream:
            assert stream.readline().strip().endswith(b',TRAJ_GT')
            parts=[]
            while True:
                block=stream.read(8*1024*1024)
                if not block:break
                block+=stream.readline()
                if fast:
                    a=pl.read_csv(block,has_header=False,schema={str(i):pl.Float32 for i in range(29)}).to_numpy(order='c')
                else:
                    a=np.fromstring(block.replace(b'\r',b'').replace(b'\n',b','),dtype='f',sep=',')
                parts.append(a.reshape(-1,29))
    data=np.vstack(parts)
    del parts
    x=data[:,1:25];y=data[:,-1];rate=round((len(y)-1)/(data[-1,0]-data[0,0]))
    size=int(rate*.36);features=[];labels=[];spans=[]
    cuts=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(y)]
    for i,j in zip(cuts,cuts[1:]):
        if not np.isfinite(y[i]) or y[i]<0 or j-i<size:continue
        for st in range(i+(j-i)%size//2,j-size+1,size):
            a=x[st:st+size];m=np.log1p(a.std(0));d=np.log1p(np.diff(a,axis=0).std(0))
            b=m.reshape(3,8)
            features.append(np.r_[m,d-m,(b-b.mean(1,keepdims=True)).ravel(),np.abs(a).mean(0)/(a.std(0)+1)])
            labels.append(int(y[i]));spans.append([st,st+size])
    with f.open('rb') as raw:h=hashlib.file_digest(raw,'sha256').hexdigest()
    np.savez(target,x=np.array(features),y=labels,span=spans,sha=h,rate=rate)
    return name
if __name__=='__main__':
    files={}
    for line in (p/'records.txt').read_text().splitlines():
        if line.startswith('emg_gestures') and '-repeats_short-' in line:files.setdefault(line.split('-')[1],line)
    with cf.ThreadPoolExecutor(2 if fast else 3) as pool:
        for i,k in enumerate(pool.map(process,reversed(list(files.values())) if fast else files.values())):
            print(i,k,flush=True)
