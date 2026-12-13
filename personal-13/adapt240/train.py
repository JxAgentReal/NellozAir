"""Train only the personal96 neural modules. Keep estimator, seeds, schedule, and test membership fixed."""
from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'personal96'))
import train
train.out=out
a,x=train.dataset()
for tag in sys.argv[1:]:
    for kind,seed in [(0,551),(1,552),(1,553)]:
        train.fit(tag,kind,seed,a,x)
        obj=train.torch.load(out/f'{tag}_net{kind}_{seed}.pt',map_location='cpu',weights_only=True)
        assert obj['train']==train.json.load(open(out/'splits.json'))[tag]['train']
        train.np.savez(out/f'{tag}-head{seed}.npz',mean=obj['mean'].numpy(),std=obj['std'].numpy(),lags=obj['lags'],**{n:v.numpy() for n,v in obj['state'].items()})
