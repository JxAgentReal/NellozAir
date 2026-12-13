from policy import *
import inspect
from textwrap import dedent
source=dedent(inspect.getsource(personal.Personal.paired))
a=source.index('        held(5') if '        held(5' in source else source.index('    held(5')
b=source.index('    if ready:')
p=np.load('A.npz')['base']
aux=make_aux()
frozen=Frozen()
import simulate
simulate.Frozen=lambda:frozen
for rule in ['held(5,.49)','held(6,.55)','held(6,.55) or held(3,.63)','held(5,.55) or (held(7,.42) and min(v[4] for v in window[-4:])>=6)','held(6,.55) or (held(7,.35) and min(v[4] for v in window)>=6)','held(6,.55) or (held(7,.32) and min(v[4] for v in window)>=6 and raw>=.08)','held(6,.55) or (held(7,.36) and min(v[4] for v in window)>=5 and raw>=.15)']:
    exec(source[:a]+'    '+rule+')\n'+source[b:])
    personal.Personal.paired=paired
    import contextlib,io
    with contextlib.redirect_stdout(io.StringIO()):
        r=sim(A,p,aux,2,personal)
    print(rule,r['TP'],r['FP'],r['daily_FP'],r['median_cue_s'])
