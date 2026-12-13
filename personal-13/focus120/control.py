"""Additional sensitivity check with previous pre-registered conservative confirmation settings."""
from score import *
from collections import Counter
strict=json.loads((old/'confirm_lock.json').read_text())
assert strict['lag']==1 and strict['delta']==0 and strict['context']==pol['context_limit']
for tag in sys.argv[1:]:
    p=load(tag)
    doc={}
    for name,q in [('prior',p[2]),('refit',probs(p,fixed))]:
        r=report(p,q,strict['intent'],True)
        if name=='prior' and tag!='within':
            assert r['confusion']==json.loads((old/f'confirm_{tag}.json').read_text())['confusion']
        doc[name]=r
        print(tag,name,concise(r))
        print(dict(Counter(names[e['predicted']] for e in r['events'] if e.get('everyday'))))
    save('strict_'+tag+'.json',doc)
