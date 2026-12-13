from cascade import *
import collections
labels=json.load(open(root/'round60/results.json'))['classes']
locked=json.load(open(here/'policies.json'))
report=dict(selection_hash=sha(here/'policies.json'),labels=labels,split_hash=sha(here/'splits.json'),results={})
for tag in ['dev','transfer','current']:
    data=evaluate(tag,list(locked.values()),True)
    scores=report['results'][tag]=dict(zip(locked,data))
    if tag=='current':
        prior=json.load(open(root/'round100/scores.json'))['scores']['full100-check-candidate']
        assert prior['confusion']==data[0]['confusion']
    if tag=='dev':
        prior=json.load(open(root/'round80/scores.json'))['scores']['plus15-last5-candidate']
        assert prior['confusion']==data[0]['confusion']
    for k,x in scores.items():
        x['daily_errors']=dict(collections.Counter(labels[v['predicted']] for v in x['events'] if v.get('everyday')))
        print(tag,k,x['TP'],x['FP'],x['FN'],x['daily_FP'],round(x['F1'],4),np.rint(x['cue_to_hit_ms']).astype(int),x['daily_errors'] if k in ['baseline','primary'] else '',flush=True)
    (here/'benchmark.json').write_text(json.dumps(report,indent=2))
