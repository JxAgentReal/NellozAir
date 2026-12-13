"""Export neural add-ons as numeric arrays, independently of training runtime."""
from train import *
for kind,seed in [(0,551),(1,552),(1,553)]:
    obj=torch.load(out/f'current_net{kind}_{seed}.pt',map_location='cpu',weights_only=True)
    assert obj['train']==json.load(open(out/'splits.json'))['current']['train']
    np.savez(out/f'head{seed}.npz',mean=obj['mean'].numpy(),std=obj['std'].numpy(),lags=obj['lags'],**{n:v.numpy() for n,v in obj['state'].items()})
