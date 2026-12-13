from binary import *
import hashlib
def export():
    ds=old+A+B
    lda=fit(ds,'lda',True)
    tree=fit3(ds,'tree',True,False)
    tree.n_jobs=1
    assert list(lda.classes_)==list(range(14)) and list(tree.classes_)==[0,1,2]
    obj=dict(lda=lda,tree=tree,temperature=json.load(open('stack.json'))['temperature'],
             base='f65249859cbfaf201352a99bbb93f46f21b6383dbd8cc857202aaab6346a9a0c')
    path=Path('short.joblib')
    joblib.dump(obj,path,compress=2)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    Path('short.sha256').write_text(digest)
    print(digest, len(extra),sum(len(d[4]) for d in ds))
if __name__=='__main__':export()
