from cascade import *
cases=[policy()]+[policy('context_'+s,t,v) for s in ['mined','local_env','public_env'] for t in [.35,.45,.55,.65,.75,.85] for v in [2,3]]
rows=evaluate('dev',cases)
base=rows[0]
def cost(r):
    return r['FP']+r['daily_FP']*2+1.25*r['FN']+r['cue_to_hit_ms'][0]/1000
ok=[r for r in rows[1:] if r['TP']>=base['TP']-3 and r['cue_to_hit_ms'][0]<=base['cue_to_hit_ms'][0]+375]
(here/'dev_context.json').write_text(json.dumps(rows,indent=2))
for a in rows:
    print(list(a['policy'].values()),a['TP'],a['FP'],a['daily_FP'],round(a['cue_to_hit_ms'][0]))
if ok:
    best=min(ok,key=cost)
    print('best',best['policy'])
    (here/'policy.json').write_text(json.dumps(best['policy'],indent=2))
