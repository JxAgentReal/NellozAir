"""Nelloz 250 offline reader. Binary packet input only."""
from pathlib import Path
import sys,json,hashlib,struct,joblib
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent/'adapt240'))
from worker240 import Adapted
from live import both,short,features,pattern,rest_inputs,fast_predict,frame,candidate,np
from filter250 import apply
class Live250(Adapted):
    def __init__(self):
        super().__init__()
        for path,digest in json.loads((DIR/'hashes.json').read_text()).items():
            if hashlib.sha256((DIR/path).read_bytes()).hexdigest()!=digest:raise ValueError('Mismatch '+path)
        self.rule=json.loads((DIR/'policy.json').read_text())
        self.newmodel=joblib.load(DIR/'full-activity.joblib')
    def step(self,serial,t,window):
        m=self.model
        if self.prev is None or serial!=self.prev[0]+1 or not 0<t-self.prev[1]<=.19:
            m.reset()
            self.action.reset()
            self.legacy.prev=None
        self.prev=(serial,t)
        m.x.append(both(window)[0,248:])
        m.u.append(short(window[-1024:])[0])
        x=np.stack(m.x);u=np.stack(m.u)
        xf=x.astype('f');uf=u.astype('f')
        gate=m.gate.predict_proba(pattern(xf[-1:],uf[-1:]))[:,1]
        ctx=m.verifier.predict_proba(features(xf,uf)[-1:])[:,1] if len(x)>=17 else np.ones(1)
        rr=rest_inputs(xf[-1:],uf[-1:])[0]
        activity=fast_predict(self.newmodel,rr)
        mix=self.rule['mix']
        blended=activity if mix==1 else (1-mix)*fast_predict(self.rest,rr)+mix*activity
        trig=m.classify(x,u)[None,:]
        p,level=frame(m.posterior[None,:],trig,gate,ctx,blended,self.policy)
        k,v,val=candidate(p,trig,level,self.policy,ctx)
        p,val=apply(p,val,activity,self.rule)
        k,v,v2=candidate(p,trig,level,self.policy,ctx)
        val=np.where(val<0,-abs(v2),v2)
        output=self.action.step(t,int(k[0]),float(v[0]),float(val[0]))
        names=m.det.p['classes']
        pose=int(p[0].argmax())
        aux=self.legacy.step(serial,t,window)[3:]
        if not np.isfinite(p).all() or not np.isfinite(aux).all():raise ValueError('Invalid prediction')
        return ('-' if output is None else names[output],names[pose] if pose<13 else 'everyday',float(p[0,pose]),*aux)
if __name__=='__main__':
    classifier=Live250()
    print('ready',flush=True)
    while True:
        packet=sys.stdin.buffer.read(49168)
        if len(packet)!=49168:break
        serial,t=struct.unpack_from('<Qd',packet)
        raw=np.frombuffer(packet,dtype='<u2',offset=16).reshape(3072,8)
        print(*classifier.step(serial,t,raw),flush=True)
