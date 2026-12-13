from evaluate260 import *
fold=np.load(out/'folds.npy')
p=compute('full','240')
p_cv=[r.copy() for r in p]
for i in range(3):
    guess=compute(f'fold{i}','240')
    for cur,arr in zip(p_cv,guess):cur[fold==i]=arr[fold==i]
for tag,preds in [('oof',p_cv),('full',p)]:
    np.savez_compressed(out/f'predictions-{tag}.npz',p=preds[0],k=preds[1],v=preds[2],s=preds[3],parts=parts,y=a['y'],t=np.concatenate([d[3] for d in ds]))
    for name,g in [('control',['control']),('control-day',['control','daily']),('all108',['train','dev','test'])]:
        if tag=='oof' and name!='all108':continue
        r=score(preds,g)
        save(name+'-'+tag,r)
        print(tag,name,*[round(r[key],4) if r[key]!=None else None for key in ['TP','FP','FN','daily_FP','F1','mAP','PPL','daily_PPL','daily_accuracy']])
        print([(k,v['hit'],v['total'],v['FP']) for k,v in r['per_class'].items() if v['total'] or v['FP']])
        print('daily',[e['predicted'] for e in r['events'] if e.get('everyday')])
for tag in ('240','250','260'):
    pred=np.load(out/f'predictions-{tag}.npz')
    r=score([pred[k] for k in ('p','k','v','s')],['control','daily'])
    save('control-day-'+tag,r)

