"""Research-only packet reader. No live hardware, keyboard, clipboard or cursor effects."""
import sys
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'personal96'))
from personal import *
class Focus(Personal):
    def __init__(self,mode='refit'):
        Stream.__init__(self,'primary')
        self.weights=[dict(np.load(out/f'head{j}.npz')) for j in (551,552,553)]
        self.rule=json.loads((out/'lock.json').read_text())[mode]
        self.mix=dict(w=self.rule['weight'],bg=self.rule['bg'],lag=.5)
        self.det.policy.update(min_intent=self.rule['intent'])
    def classify(self,x,u):
        q=super().classify(x,u)
        if self.rule['temperature']==1:return q
        return softmax(np.log(np.maximum(q,1e-100))/self.rule['temperature'])
if __name__=='__main__':
    reader=Focus()
    for path in sys.argv[1:]:
        reader.reset()
        for row in map(json.loads,open(path,'rb')):
            rec=reader.feed(row)
            if rec and rec['gesture']:print(json.dumps(rec),flush=True)
