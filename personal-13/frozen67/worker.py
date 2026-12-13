import sys,hashlib,struct
from pathlib import Path
from hybrid_detector import HybridDetector,np,joblib
ROOT=Path(__file__).resolve().parent
SHA='f65249859cbfaf201352a99bbb93f46f21b6383dbd8cc857202aaab6346a9a0c'
class Frozen(HybridDetector):
    def __init__(self):
        path=ROOT/'personal-67.joblib'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise RuntimeError('Model checksum mismatch')
        self.params=joblib.load(path)
        self.config=self.params['hybrid']
        for m in self.params['models']:
            if hasattr(m,'n_jobs'):m.n_jobs=1
        self.reset()
    def decide(self,q,seconds):
        self.raw=q
        return super().decide(q,seconds)
if __name__=='__main__':
    det=Frozen()
    print('ready',flush=True)
    prev=None
    while True:
        packet=sys.stdin.buffer.read(16+49152)
        if len(packet)!=49168:break
        serial,t=struct.unpack_from('<Qd',packet)
        if prev is None or serial!=prev+1:det.reset()
        prev=serial
        label=det.step(np.frombuffer(packet,dtype='<u2',offset=16).reshape(3072,8),t)
        k=int(det.raw.argmax())
        print(label or '-',det.params['classes'][k],round(float(det.raw[k]),4),flush=True)
