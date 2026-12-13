from compare import *
from types import SimpleNamespace as NS
from unittest.mock import patch
from collections import Counter
import before
sys.path.insert(0,str(Path('../../NellozAir-FastPath').resolve()))
sys.path.insert(0,'../frozen67')
from worker import Frozen
from nelloz import personal
class Fake:
    def __init__(self,mode):
        self.mode=mode
    def focus(self):return (1,1) if self.mode==3 else None
    def edit_target(self,selection=True):return (1,1) if self.mode==2 else None
    def cut_confirmed_text(self,*a):return False
    def copy_selected(self):return None
    def clipboard_changed(self,*a):return False
    def paste_clipboard(self,*a):return False
def score(ds,streams,j):
    tp=fp=fn=daily=0
    log=[];delays=[]
    for _,k,x,t,e,v,d in ds:
        gold=[s for s,c in e if c==j]
        last=-np.inf
        for now in streams[k]:
            if now-last<2.5:continue
            i=np.searchsorted(t,now,side='right')-1
            if i<0 or not v[i]:continue
            last=now
            match=next((s for s in gold if 0<=now-s<=2.125),None)
            if match is None:
                fp+=1
                daily+=int(d[i])
            else:
                tp+=1;gold.remove(match);delays.append(now-match)
            log.append((k,float(now),match is not None))
        fn+=len(gold)
    return dict(TP=tp,FP=fp,FN=fn,daily_FP=daily,F1=2*tp/(2*tp+fp+fn),median_cue_s=float(np.median(delays)) if delays else None,log=log)
def sim(ds,base,extra,mode,impl):
    det=Frozen()
    result={}
    with patch.object(impl.Personal,'worker'):
        p=impl.Personal()
        p.thread.join()
    p.diag_until=0
    p.profile=NS(classify=lambda a:a[1])
    p.extractor=NS(clear=lambda:None,feed=lambda a:a[1])
    p.feed=lambda a,t:a[0]
    p.signal_success=lambda *a:None
    d=Fake(mode)
    c=NS(pressed_at=None,middle_pressed=False,scroll_started=None,last_edge=0,roll_up=False)
    cmd=NS(taps=[],count=None,contacts=set(),feed=lambda *a,**kw:None)
    off=0
    transfers=joblib.load('transfer.joblib')
    for r,k,x,t,e,v,rest in ds:
        det.reset();p.clear()
        if mode==3:p.copied=(42,np.inf)
        stream=result[k]=[]
        def mark(label,now,desktop):
            if label==names[mode]:stream.append(now)
        p.clipboard_action=mark
        features={i:(i,pose) for i,pose in transfers[k]}
        predictions={}
        for i,ti in enumerate(t):
            q=base[off+i]
            j=q.argmax()
            label=det.decide(q,ti)
            pred=(label or '-',names[j],round(float(q[j]),4))
            predictions[192+i*16+3]=(pred,None if extra is None else extra[off+i])
        off+=len(x)
        for i in sorted(features.keys()|predictions.keys()):
            ti=t[0]+(i-192)/128
            pred,aux=predictions.get(i,(None,None))
            if aux is not None:p.aux=aux
            p.route((pred,features.get(i)),ti,cmd,c,d)
    return score(ds,result,mode)
def report(ds,p,extra,impl):
    out={}
    import contextlib,io
    for j in (2,3):
        with contextlib.redirect_stdout(io.StringIO()):
            ev=sim(ds,p,extra,j,impl)
        print(impl.__name__,names[j],{k:v for k,v in ev.items() if k!='log'})
        out[names[j]]=ev
    return out
if __name__=='__main__':
    a=np.load('A.npz');p=a['base']
    report(A,p,None,before)
