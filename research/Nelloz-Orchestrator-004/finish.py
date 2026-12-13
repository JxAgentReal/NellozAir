"""After training: validate, freeze, evaluate once and generate the research outputs."""
import time
from pathlib import Path
import json
folder=Path(__file__).resolve().parent
def ready():
    path=folder/'L_curve.json'
    return path.is_file() and json.loads(path.read_text(encoding='utf8'))['complete']
if __name__=='__main__':
    while not ready():
        time.sleep(2)
    import verify, evaluate, budgets, bundle, band_replay, legacy, uncertainty
    from scaling import cfg,read,torch,log,OUT
    verify.main()
    if not (OUT/'locked.json').exists():
        evaluate.lock(list(cfg['widths']),{'SML':['S','M','L'],'ML':['M','L'],'SML-stable':['S','M','L']})
    budgets.run('validation',[read('locked.json')[k] for k in ('best_reference','best_new')])
    bundle.package()
    bundle.check()
    torch.set_num_threads(4)
    log('stream parity verified. Starting fixed historical evaluation.')
    evaluate.test()
    budgets.run('test',[read('locked.json')[k] for k in ('best_reference','best_new')])
    legacy.main()
    band_replay.score()
    uncertainty.main()
    log('all comparisons complete')
