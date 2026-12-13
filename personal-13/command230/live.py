"""Causal worker for Nelloz 230. Binary windows in, predictions out. No desktop access."""
import sys,struct,json,hashlib
from pathlib import Path
import importlib.util
import numpy as np
import joblib
DIR=Path(__file__).resolve().parent
BASE=DIR.parent
sys.path.insert(0,str(BASE/'focus220'))
from calibrated_stream import CalibratedFocus
from stream import both,short,features,pattern
from rest import features as rest_inputs, fast_predict
from engine import frame,candidate,Confirm
from threadpoolctl import threadpool_limits
limit=threadpool_limits(limits=1)
spec=importlib.util.spec_from_file_location('paired68',BASE/'grip68/live.py')
paired=importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)

class Live:
    def __init__(self):
        checks=json.loads((DIR/'checksums.json').read_text())
        for path,digest in checks.items():
            if hashlib.sha256((BASE/path).read_bytes()).hexdigest()!=digest:
                raise RuntimeError('Model checksum mismatch: '+path)
        self.model=CalibratedFocus()
        self.legacy=paired.Live()
        self.policy=json.loads((DIR/'policy-gate.json').read_text())
        self.action=Confirm(self.policy)
        self.rest=joblib.load(DIR/'rest.joblib')
        self.prev=None
        for clf in [*self.model.model['base'],*self.model.model['models'].values(),self.model.gate,self.model.verifier]:
            if hasattr(clf,'n_jobs'):clf.n_jobs=1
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
        activity=fast_predict(self.rest,rest_inputs(xf[-1:],uf[-1:])[0])
        trig=m.classify(x,u)[None,:]
        p,level=frame(m.posterior[None,:],trig,gate,ctx,activity,self.policy)
        k,v,val=candidate(p,trig,level,self.policy,ctx)
        output=self.action.step(t,int(k[0]),float(v[0]),float(val[0]))
        names=m.det.p['classes']
        pose=int(p[0].argmax())
        aux=self.legacy.step(serial,t,window)[3:]
        if not np.isfinite(p).all() or not np.isfinite(aux).all():raise ValueError('Invalid prediction')
        return ('-' if output is None else names[output],names[pose] if pose<13 else 'everyday',float(p[0,pose]),*aux)
if __name__=='__main__':
    classifier=Live()
    print('ready',flush=True)
    while True:
        packet=sys.stdin.buffer.read(49168)
        if len(packet)!=49168:break
        serial,t=struct.unpack_from('<Qd',packet)
        raw=np.frombuffer(packet,dtype='<u2',offset=16).reshape(3072,8)
        print(*classifier.step(serial,t,raw),flush=True)
