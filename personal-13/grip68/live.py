"""Fused clipboard predictions. Existing commands consume the frozen output unchanged."""
import sys,struct,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'frozen67'))
from worker import Frozen,SHA,np,joblib
from short import short
from fusion import mix

class Live:
    def __init__(self):
        self.base=Frozen()
        self.prev=None
        path=ROOT/'short.joblib'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=(ROOT/'short.sha256').read_text().strip():
            raise ValueError('Grip model checksum differs')
        self.obj=joblib.load(path)
        if self.obj['base']!=SHA:raise ValueError('Incompatible frozen version')
    def step(self,serial,t,window):
        if self.prev is None or serial!=self.prev+1:self.base.reset()
        self.prev=serial
        label=self.base.step(window,t)
        p=self.base.raw
        k=int(p.argmax())
        x=short(window[-1024:])
        q=self.obj['lda'].predict_proba(x)
        tree=self.obj['tree'].predict_proba(x)[0]
        cal=mix(p[None,:],q,self.obj['temperature'])[0]
        return (label or '-',self.base.params['classes'][k],round(float(p[k]),4),
                *map(float,(*cal[2:4],*tree[1:3],*p[2:4])))
if __name__=='__main__':
    live=Live()
    print('ready',flush=True)
    while True:
        packet=sys.stdin.buffer.read(16+49152)
        if len(packet)!=49168:break
        serial,t=struct.unpack_from('<Qd',packet)
        print(*live.step(serial,t,np.frombuffer(packet,dtype='<u2',offset=16).reshape(3072,8)),flush=True)
