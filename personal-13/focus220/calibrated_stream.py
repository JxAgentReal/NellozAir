"""Final research-only classifier with independent command confirmation. Does not interact with the Windows input subsystem."""
from motion_stream import *
from calibration import transform
class CalibratedFocus(MotionFocus):
    def __init__(self):
        super().__init__()
        self.correction=np.asarray(json.loads((motion_dir/'calibration.json').read_text())['weights'])
        self.accept=json.loads((motion_dir/'accept.json').read_text())
        assert np.all(self.correction[1:3]==0) and self.accept['span']==1 and self.accept['disagree']==0
        self.det.policy['min_intent']=self.accept['gate']
        self.params['confirm']['min_conf']=self.accept['floor']
    def likelihood(self,x,u):
        q,a,t=super().likelihood(x,u)
        q=transform(q,0.5,0.5,self.correction)
        return q,a,t
if __name__=='__main__':
    reader=CalibratedFocus()
    for path in sys.argv[1:]:
        reader.reset()
        for row in map(json.loads,open(path,'rb')):
            result=reader.feed(row)
            if result and result['gesture']:print(json.dumps(result),flush=True)
