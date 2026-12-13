"""Nelloz 240. Same binary interface as 230. Standalone replay, no OS input."""
from pathlib import Path
import sys,json,hashlib,struct
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent/'command230'))
from live import Live,np
class Adapted(Live):
    def __init__(self):
        super().__init__()
        for k,digest in json.loads((DIR/'hashes.json').read_text()).items():
            if hashlib.sha256((DIR/k).read_bytes()).hexdigest()!=digest:raise ValueError('Mismatch '+k)
        cfg=json.loads((DIR/'policy.json').read_text())
        if cfg['teacher']!=0 or cfg['base']!=.65:raise ValueError('Incompatible trigger')
        self.model.weights=[dict(np.load(DIR/f'full-head{j}.npz')) for j in (551,552,553)]
        self.model.motion=dict(np.load(DIR/'motion/full-head.npz'))
        self.model.params['posterior']['mix']=cfg['motion']
        self.model.cal.update({k:cfg[k] for k in ('lag','temperature','bg')})
if __name__=='__main__':
    reader=Adapted()
    print('ready',flush=True)
    while True:
        packet=sys.stdin.buffer.read(49168)
        if len(packet)!=49168:break
        serial,t=struct.unpack_from('<Qd',packet)
        raw=np.frombuffer(packet,dtype='<u2',offset=16).reshape(3072,8)
        print(*reader.step(serial,t,raw),flush=True)
