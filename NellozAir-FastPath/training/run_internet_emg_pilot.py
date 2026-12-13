import argparse, json, sys
from pathlib import Path
from time import monotonic
from collections import Counter
import ctypes
root=Path(__file__).resolve().parents[1]
p=root/'.fastpath'
opts=argparse.ArgumentParser(description='Compare emg2pose alone with auxiliary public EMG data.')
opts.add_argument('--output', type=Path, required=True)
opts.add_argument('--external-cache', type=Path, default=p/'emg-features')
args=opts.parse_args()
sys.path[:0]=[str(root/'training'),str(root),str(p/'emg-train-deps'),str(p/'emg-torch'),str(p/'emg2pose-teacher/deps')]
import numpy as np
import torch
from torch.nn import functional as F
from compare_meta_and_emg import matched_recording, direct_probabilities, Network, results, macro_ap, noisy
from train_meta_corpus import POSES, roster, validation_roster, participant_round_robin, select_epoch_limits, counting_test, quality_checks, GestureEventMetrics
archive=p/'emg2pose-full'
spec=archive/'features'
cpu=ctypes.WinDLL('kernel32')
cpu.GetCurrentProcess.restype=ctypes.c_void_p
cpu.SetPriorityClass.argtypes=(ctypes.c_void_p,ctypes.c_ulong)
cpu.SetPriorityClass(cpu.GetCurrentProcess(),0x4000)
torch.set_num_threads(3)
torch.manual_seed(28104)
val,test=validation_roster(archive),roster(archive)
snap=sorted((archive/'teacher-windows').glob('*.npz'))
fold={role:[] for role in ('train','validation','test')}
positive=np.zeros(len(POSES),dtype=np.int64)
total=0
for path in snap:
    if not (spec/path.name).is_file():
        continue
    person=path.stem.split('--',2)[1]
    role='validation' if person in val else 'test' if person in test else 'train'
    with np.load(path,allow_pickle=False) as doc:
        y=doc['truth']
    if not len(y):
        continue
    fold[role].append((path,False))
    if role=='train':
        positive+=y.sum(0)
        total+=len(y)
batch_weights=torch.from_numpy(np.clip(np.sqrt((total-positive)/np.maximum(positive,1)),1,32).astype(np.float32))
external_x,external_y=[],[]
sources=Counter()
data=args.external_cache
external_files=sorted({path for pattern in ('epn-training-*.npz','grab-day*-*.npz','ozdemir-*.npz','meta-frl-*.npz')
                       for path in data.glob(pattern)})
for path in external_files:
    with np.load(path,allow_pickle=False) as doc:
        x,y=doc['x'],doc['y']
        sources[str(doc['source'].item())]+=1
    external_x.append(x)
    external_y.append(y.astype(np.int64))
ext_x=torch.from_numpy(np.concatenate(external_x))
ext_y=torch.from_numpy(np.concatenate(external_y))
print('SNAPSHOT',len(snap), 'folds',{k:len(v) for k,v in fold.items()},'training windows',total,
      'external groups',sources,'external windows',len(ext_y),flush=True)

models=(Network(),Network())
models[1].load_state_dict(models[0].state_dict())
aux=torch.nn.Linear(96,int(ext_y.max())+1)
optimizers=(torch.optim.AdamW(models[0].parameters(),lr=.0006),
            torch.optim.AdamW([*models[1].parameters(),*aux.parameters()],lr=.0006))

def infer(items):
    scores=([],[])
    y=[]
    for path,_ in items:
        x,_,truth,_=matched_recording(path,spec)
        for i,m in enumerate(models):
            scores[i].append(direct_probabilities(m,torch.from_numpy(x)))
        y.append(truth)
    return [np.concatenate(s) for s in scores],np.concatenate(y)

start=monotonic()
for epoch in (1,2):
    train=participant_round_robin(fold['train'],np.random.default_rng([28104,epoch]))
    for m in models:
        m.train()
    blocks=(len(train)+47)//48
    ext_order=torch.randperm(len(ext_y))
    external_batches=ext_order.tensor_split(blocks)
    for block,offset in enumerate(range(0,len(train),48)):
        records=[matched_recording(path,spec) for path,_ in train[offset:offset+48]]
        x=torch.from_numpy(np.concatenate([row[0] for row in records]))
        y=torch.from_numpy(np.concatenate([row[2] for row in records]))
        indices=torch.randperm(len(x)).split(1024)
        ext=external_batches[block].tensor_split(len(indices))
        for ids,extra in zip(indices,ext,strict=True):
            batch=noisy(x[ids].float())
            truth=y[ids].float()
            for i,(net,opt) in enumerate(zip(models,optimizers,strict=True)):
                opt.zero_grad(set_to_none=True)
                scores,_=net(batch)
                loss=F.binary_cross_entropy_with_logits(scores,truth,pos_weight=batch_weights)
                if i and len(extra):
                    # Only the two frequency bands common to all sensors are present.
                    ext_batch=torch.zeros((len(extra),7,5,8),dtype=torch.float32)
                    ext_batch[:,-5:,:2]=ext_x[extra].float()
                    loss=loss+.15*F.cross_entropy(aux(net.embed(ext_batch)),ext_y[extra])
                loss.backward()
                opt.step()
        if (block+1)%25==0 or block+1==blocks:
            print(f'Epoche {epoch}/2 Block {block+1}/{blocks}',flush=True)

v,truth=infer(fold['validation'])
limits=[select_epoch_limits(fold['validation'],s,truth)[0] for s in v]
scores,truth=infer(fold['test'])
comparisons=[results(s,truth,l) for s,l in zip(scores,limits,strict=True)]
replay=GestureEventMetrics(*limits)
offset=0
for path,offside in fold['test']:
    with np.load(path,allow_pickle=False) as pack:
        frames=pack['frame']//128
    end=offset+len(frames)
    replay.update(frames,truth[offset:end],scores[0][offset:end],scores[1][offset:end],offside=offside)
    offset=end
counts=[counting_test(fold['test'],s,truth,l,l)['before'] for s,l in zip(scores,limits,strict=True)]
review=quality_checks(replay,*counts)
report={'snapshot':len(snap),'folds':{k:{'recordings':len(rows),'people':len({path.stem.split('--',2)[1] for path,_ in rows})} for k,rows in fold.items()},
        'external_groups':dict(sources),'external_windows':len(ext_y),'epochs':2,'macro_ap':[macro_ap(c) for c in comparisons],
        'quality_review':review,'by_pose':comparisons,'elapsed_seconds':round(monotonic()-start,1),
        'notes':'Paired direct EMG networks, same archive windows and seeds. External labels train only the auxiliary classifier. Scores use kinematic archive labels.'}
out=args.output.resolve()
out.parent.mkdir(parents=True,exist_ok=True)
out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
with out.with_suffix('.npz').open('wb') as stream:
    np.savez(stream,poses=POSES,thresholds=np.asarray(limits[1],dtype=np.float32),**{k:v.detach().numpy() for k,v in models[1].state_dict().items()})
print('FERTIG',json.dumps({k:v for k,v in report.items() if k!='by_pose'}),flush=True)
