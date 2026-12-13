from pathlib import Path
src=Path('evaluate.py').read_text().replace("results.json","motion.json")
src=src.replace("    for name in probs.files:", """    probs={'baseline':probs['baseline'],**dict(np.load('motion%d.npz'%fold))}
    for name in probs:""").replace('        curve=',"""        curve=""")
exec(src)
