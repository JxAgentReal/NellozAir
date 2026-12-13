"""Additional exploratory comparison, original locked tested policy kept for contrast."""
from cascade import *
from collections import Counter
cases=json.load(open(here/'policies.json'))
cases.update(adaptive=dict(policy('mined',.25,2),adaptive=True,context_limit=.65,dynamic=0,static=0),
             rapid=dict(policy('mined',.25,1),context_limit=.65,dynamic=0,static=0),
             targeted=dict(policy('mined',.25,1),context_limit=.80,dynamic=0,static=0))
labels=json.load(open(root/'round60/results.json'))['classes']
(here/'variants.json').write_text(json.dumps(cases,indent=2))
report={}
for tag in ['dev','transfer','current','nodaily']:
    report[tag]=dict(zip(cases,evaluate(tag,list(cases.values()),True)))
    for k,x in report[tag].items():
        x['daily_errors']=dict(Counter(labels[v['predicted']] for v in x['events'] if v.get('everyday')))
        if k in ['baseline','primary','adaptive','rapid','targeted','strict','public']:
            print(tag,k,x['TP'],x['FP'],x['FN'],x['daily_FP'],round(x['F1'],4),np.rint(x['cue_to_hit_ms']).astype(int),x['daily_errors'] if tag=='nodaily' else '',flush=True)
    (here/'variants_results.json').write_text(json.dumps(report,indent=2))
prior=json.load(open(root/'round100/scores.json'))['scores']['nodaily-challenge-candidate']
assert prior['confusion']==report['nodaily']['baseline']['confusion']
