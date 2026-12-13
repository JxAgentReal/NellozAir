from cascade import *
# Only dev. Weight finger wiggling more strictly because it dominates development confusions.
cases=[policy()]+[dict(policy(s,.35,2),context_limit=t,dynamic=d,static=f)
    for s in ['mined','local_env','public_env'] for t in [.65,.75,.80,.85] for d in [0,.5,.75] for f in [0,.25]]
rows=evaluate('dev',cases)
base=rows[0]
def cost(r):
    return r['FP']+r['daily_FP']*2+1.25*r['FN']+r['cue_to_hit_ms'][0]/1000
ok=[r for r in rows[1:] if r['TP']>=base['TP']-3 and r['cue_to_hit_ms'][0]<=base['cue_to_hit_ms'][0]+375]
(here/'dev_targeted.json').write_text(json.dumps(rows,indent=2))
for a in [base]+sorted(ok,key=cost)[:8]:
    print(list(a['policy'].values()),a['TP'],a['FP'],a['daily_FP'],round(a['cue_to_hit_ms'][0]))
best=min(ok,key=cost)
pol=best['policy']
locked={'baseline':policy(),'temporal_only':policy(votes=2),'intent_only':policy('mined',.35,1),'simple':policy('mined',.35,2),
         'primary':pol,'public':dict(pol,source='public_env'),'local_env':dict(pol,source='local_env'),
         'conservative':dict(pol,context_limit=.85,dynamic=.75,static=.25),
         'strict':dict(pol,context_limit=.85,dynamic=1,static=.75)}
print('primary',pol)
(here/'policies.json').write_text(json.dumps(locked,indent=2))
