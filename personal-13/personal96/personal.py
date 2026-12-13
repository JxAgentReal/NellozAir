"""Offline research reader, same packet interface as three_stage/stream.py. No Windows outputs."""
from pathlib import Path
import sys
dest=Path(__file__).resolve().parent
sys.path.insert(0,str(dest.parent/'three_stage'))
from stream import *
from scipy.special import ndtr
def layer(x,w,stem):
    return x@w[stem+'.weight'].T+w[stem+'.bias']
def act(x,w,stem):
    x=x-x.mean(-1,keepdims=True)
    x=x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-5)
    x=x*w[stem+'.weight']+w[stem+'.bias']
    return x*ndtr(x)
def neural(w,feats):
    h=feats[np.maximum(0,len(feats)-1-w['lags'])]
    z=np.clip((h-w['mean'])/w['std'],-5,5)
    z=act(layer(z,w,'encode.0'),w,'encode.1').flatten()
    return layer(act(layer(z,w,'mix.1'),w,'mix.2'),w,'mix.5')
class Personal(Stream):
    def __init__(self,conservative=False):
        super().__init__('primary')
        self.weights=[dict(np.load(dest/f'head{j}.npz')) for j in [551,552,553]]
        self.mix=json.load(open(dest/'lock.json'))['candidate']
        if conservative:
            policy=json.load(open(dest/'confirm_lock.json'))
            assert policy['lag']==1 and policy['delta']==0
            self.det.policy.update(min_intent=policy['intent'],context_limit=policy['context'])
    def classify(self,x,u):
        base=super().classify(x,u)
        l=x[-9:].astype('f');s=u[-9:].astype('f')
        z=l[:,248:296].reshape(-1,8,6)
        b=s[:,36:92].reshape(-1,7,8)
        rel=np.c_[z.std(1),z.mean(1),np.ptp(z,axis=2),(z-z.mean(2,keepdims=True)).reshape(-1,48),(b-b.mean(2,keepdims=True)).reshape(-1,56)]
        a=neural(self.weights[0],np.c_[l,s,rel])
        h=np.c_[l[:,:120],l[:,248:392],s[:,:92],rel]
        t=.5*(neural(self.weights[1],h)+neural(self.weights[2],h))
        p=self.mix
        logits=np.log(np.maximum(base,1e-10))*(1-p['w'])+p['w']*(p['lag']*t+(1-p['lag'])*a)
        logits[13]+=p['bg']
        return softmax(logits)
if __name__=='__main__':
    reader=Personal()
    for path in sys.argv[1:]:
        reader.reset()
        for row in map(json.loads,open(path,'rb')):
            rec=reader.feed(row)
            if rec and rec['gesture']:print(json.dumps(rec),flush=True)
