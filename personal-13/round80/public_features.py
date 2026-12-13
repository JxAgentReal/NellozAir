import os,hashlib,json,sys,zipfile,io,itertools,collections
from pathlib import Path
out=Path(__file__).resolve().parent
os.environ['OPENBLAS_NUM_THREADS']='1'
from envelope import external,np
import scipy.io,joblib
sources={
 'uci':('uci481.zip','a2c48ba5016b2414ee795ad1e02eeb86','https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip','Krilova et al. (2018), EMG Data for Gestures, UCI, doi:10.24432/C5ZP5C'),
 'pinch':('pinch.zip','57b8002da1bfffabc60cfda47f67fe29','https://zenodo.org/records/3194792/files/Pinch.zip?download=1','E. Donati (2019), EMG from forearm datasets for hand gestures recognition, doi:10.5281/zenodo.3194792'),
 'roshambo':('roshambo.zip','6adeacf1ead1dfa2e5ca2215b7ab6012','https://zenodo.org/records/3194792/files/Roshambo.zip?download=1','E. Donati (2019), EMG from forearm datasets for hand gestures recognition, doi:10.5281/zenodo.3194792'),
 'uji':('RAW_EMG.mat','c0045aac1480480c265501a7c6f3192c','https://zenodo.org/records/3469380/files/RAW_EMG.mat?download=1','KIN-MUS UJI, calibrated database of kinematics and EMG during activities of daily living, doi:10.5281/zenodo.3469380')}
meta={'license':'CC BY 4.0 https://creativecommons.org/licenses/by/4.0/','transformation':'Nonoverlapping interior 500ms windows, standardized log RMS shape, channel invariant. UCI class 1 only, Donati none only, KIN-MUS ADL subset is weak background. UCI MD5 recorded locally, Zenodo MD5 from publisher.','sources':{}}
allx={};tasks=[15,17,19,20,21,22,23,24,25]
for tag,(file,md5,url,credit) in sources.items():
    path=out/'public'/file
    assert hashlib.md5(path.read_bytes()).hexdigest()==md5
    info=meta['sources'][tag]=dict(url=url,attribution=credit,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),md5=md5)
    clips=[];index=[];subjects=set();reasons=collections.Counter()
    def add(a,participant,name,start):
        if not np.all(np.isfinite(a)) or np.std(a,axis=0).min()==0:
            reasons['flat_or_invalid']+=1;return
        subjects.add(participant)
        clips.append(a)
        index.append([participant,name,int(start)])
    def regions(mask):
        return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    if tag=='uji':
        rows=scipy.io.loadmat(path,simplify_cells=True)['RAW_EMG']
        assert len(rows)==572
        for row in rows:
            task=int(row['ADL'])
            if task not in tasks:continue
            t=row['time'];a=row['Raw_EMG']
            assert a.shape==(len(t),7) and np.allclose(np.diff(t),.001)
            for i in range(750,len(t)-750-499,500):
                add(a[i:i+500],int(row['Subject']),task,i)
        info['task_ids']=tasks
    elif tag=='uci':
        z=zipfile.ZipFile(path)
        for f in sorted(z.namelist()):
            if 'raw_data' not in f:continue
            try:x=np.loadtxt(z.open(f),skiprows=1)
            except ValueError:
                lines=z.read(f).splitlines()[1:]
                good=[l for l in lines if len(l.split())==10]
                reasons['bad_rows']+=len(lines)-len(good)
                x=np.loadtxt(good)
            for lo,hi in regions(x[:,-1]==1):
                t=x[lo:hi,0];v=x[lo:hi,1:9]
                if (np.diff(t)<0).any():reasons['nonmonotonic']+=1;continue
                for ms in range(int(t[0])+250,int(t[-1])-250-499,500):
                    l,h=np.searchsorted(t,[ms,ms+500])
                    if h-l<400 or np.diff(t[l:h]).max()>30:
                        reasons['gaps']+=1;continue
                    ids=np.searchsorted(t,np.arange(ms,ms+500),side='right')-1
                    add(v[ids],int(f.split('/')[1]),f,ms)
    else:
        z=zipfile.ZipFile(path)
        for f in sorted(z.namelist()):
            if '._' in f or not f.endswith('_ann.npy'):continue
            def load(k):return np.load(io.BytesIO(z.read(k)),allow_pickle=False)
            ann=load(f).astype(str);x=load(f.replace('_ann.npy','_emg.npy'))
            assert x.shape==(len(ann),8)
            for lo,hi in regions(ann=='none'):
                for i in range(lo+25,hi-25-99,100):
                    add(x[i:i+100],int(f.split('subject')[1].split('_')[0]),f,i)
    info.update(subjects=sorted(subjects),windows=len(clips),seconds=len(clips)*.5,rejected=dict(reasons))
    print(tag,len(subjects),len(clips),reasons,flush=True)
    if clips:allx[tag]=external(np.stack(clips))
    (out/'public'/(tag+'-index.json')).write_text(json.dumps(index))
    (out/'sources.json').write_text(json.dumps(meta,indent=2))
assert len(allx)==4
joblib.dump(allx,out/'public.joblib')
