"""Dry replay only. No desktop API is imported. Selection, target & worker delay are controlled assumptions."""
import os,sys,json,collections,contextlib,io,hashlib
from pathlib import Path
from unittest.mock import patch
out=Path(__file__).resolve().parent
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
fp=out.parents[1]/'NellozAir-FastPath'
sys.path[:0]=[str(fp),str(out.parent/'grip68'),str(out.parent/'frozen67')]
from worker import Frozen,np,joblib
from fusion import mix
from nelloz.hand_pose import HandCommands
from nelloz.controls import Pointer,Contacts
from nelloz.fist_transfer import TransferProfile
from nelloz.personal import Personal
profile=TransferProfile(fp/'.fastpath/faust-und-oeffnen.npz')
data,sf=joblib.load(out/'new.joblib')
src=(Path(__file__).resolve().parents[2]/'local/training/gestures13/train').parent
docs=json.load(open(out/'quality.json'))['documents']
pred=np.load(out/'predictions.npz')
aux=joblib.load(out.parent/'grip68'/'short.joblib')
short=np.vstack([sf[d[1]] for d in data])
lda=aux['lda'].predict_proba(short)
tree=aux['tree'].predict_proba(short)
assert np.allclose(lda,pred['lda'])
cal=mix(pred['base'],lda,aux['temperature'])
extras=np.c_[cal[:,2:4],tree[:,1:3],pred['base'][:,2:4]]
det=Frozen();names=det.params['classes']
events={};streams={};hashes={}
for sess in {d['session'] for d in docs}:
    file=src.parent.parent/'studio-bluez'/(sess+'.events.jsonl')
    hashes[sess]=hashlib.sha256(file.read_bytes()).hexdigest()
    ev=[json.loads(line)['event'] for line in file.open('rb')]
    events[sess]=[a for a in ev if a['type'] in ('gesture','orientation','gyro')]
for r,key,x,t,e,v,d in data:
    run,part=key.split('-')
    doc=next(a for a in docs if a['run']==run)
    file=src/'continuation'/doc['stream']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==doc['stream_sha256']
    rows=[json.loads(line) for line in file.open('rb')]
    j=int(part);bounds=[0]+doc['breaks']+[len(rows)]
    rows=rows[bounds[j]:bounds[j+1]]
    times=[(a['band_timestamp_us']+7812.5)/1e6 for a in rows]
    stream=[(a['at']/1e6,0,a) for a in events[doc['session']] if times[0]-.008<=a['at']/1e6<=times[-1]]
    extractor=profile.extractor()
    for i,(stamp,row) in enumerate(zip(times,rows)):
        f=extractor.feed(dict(sequence=row['sequence'],values=sum(row['samples'],[])))
        stream.append((stamp,i+1,profile.classify(f) if f is not None else None))
    streams[key]=sorted(stream,key=lambda a:a[:2])
class Sink:
    def __init__(self,mode):self.mode=mode;self.log=[]
    def record(self,k):self.log.append((self.now,k))
    def edit_target(self,selection=False):return (1,1) if self.mode=='selected' else None
    def focus(self):return (1,1) if self.mode=='armed' else None
    def cut_confirmed_text(self,target):self.record('cut');return True
    def copy_selected(self):self.record('copy');return None
    def paste_clipboard(self,*a):self.record('paste');return False
    def clipboard_changed(self,*args):return False
    def move(self,*a):pass
    def button(self,*a):pass
    def click(self,side):self.record(side)
    def enter(self):self.record('enter')
    def scroll(self,*a):self.record('scroll')
def run(model,mode,lag):
    with patch.object(Personal,'worker'):
        p=Personal()
        p.thread.join()
    p.signal_success=lambda *a:None
    class Extract:
        def clear(self):pass
        def feed(self,event):return event[0]
    p.extractor=Extract();p.profile=type('P',(),{'classify':lambda self,q:q})()
    p.diag_until=0
    p.feed=lambda ev,t:ev[1]
    result=[];logs=[]
    for r,key,x,t,events,valid,d in data:
        det.reset();p.clear()
        if mode=='armed':p.copied=(9,float('inf'))
        sink=Sink(mode);commands=HandCommands(sink.record);contacts=Contacts(sink,Pointer(sink))
        ix=np.where(pred['key']==key)[0]
        ready={}
        for i,k in enumerate(ix):
            q=pred[model][k];label=det.decide(q,t[i]);a=int(q.argmax())
            ready[192+i*16+lag]=(t[i],(label or '-',names[a],round(float(q[a]),4)),tuple(extras[k]))
        veto=[];up=[]
        for stamp,n,feature in streams[key]:
            sink.now=stamp
            commands.tick(stamp);commands.chord(commands.contacts,stamp);contacts.tick(stamp)
            if n==0:
                ev=feature
                if ev['type']=='gesture':
                    if not ev.get('synthetic'):
                        p.blocked=stamp+.45;p.confirm=None;p.grip_until=0;commands.knob=False
                    commands.hardware(ev,stamp);contacts.gesture(ev,stamp)
                else:
                    contacts.motion(ev,stamp)
                    if ev['type']=='orientation':commands.motion(ev['values'],stamp)
                continue
            pr=None
            if n in ready:
                when,candidate,ex=ready[n]
                if contacts.roll_up:up.append(when)
                if when<=p.blocked:veto.append(when)
                elif stamp-when<=.18:p.aux=ex;pr=candidate
            p.route((feature,pr),stamp,commands,contacts,sink)
        for s,k in events:
            mask=lambda at:0<=at-s<=2.125
            result.append(dict(run=key,round=r,gesture=names[k],cue=s,actions=[a for at,a in sink.log if mask(at)],
                contact_veto_ticks=sum(map(mask,veto)),palm_up_ticks=sum(map(mask,up))))
        logs.append((key,sink.log))
    return dict(cues=result,log=logs)
summary={'note':'Dry replay using original band times. Constant contexts, no OS, no handwriting. Time from cue 0 to 2125ms. Clipboard attempts logged without success. Candidate substitutes 13-way output only. No live success inferred.', 'events_sha256':hashes}
for model in ['base','candidate']:
    for mode in ['neutral','selected','armed']:
        with contextlib.redirect_stdout(io.StringIO()):
            z=run(model,mode,3 if model=='base' else 6)
        summary[model+'_'+mode]=z
        m={'neutral':{'point':'select','middle-snap':'undo','little-tap':'fullscreen','wiggle':'app-next','curl-flow':'zoom-in','extend-flow':'zoom-out'},
           'selected':{'peace':'cut','grip':'copy'},'armed':{'spread':'paste'}}[mode]
        print(model,mode,{g:sum(v in a['actions'] for a in z['cues'] if a['gesture']==g) for g,v in m.items()})
(out/'routes.json').write_text(json.dumps(summary,indent=2,default=lambda v:v.item()))
