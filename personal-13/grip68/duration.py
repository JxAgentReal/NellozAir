from policy import *
def search():
    aux=make_aux()
    cal,tree,raw,votes=measures(A,aux,2).T
    p=np.load('A.npz')['base']
    blocked=p[:,[1,9,10]].max(1)>=.40
    y=supervision(A)
    out=[]
    # Validation only. Compare duration of sustained evidence vs a single peak.
    for n in (4,5,6,7,8,9):
        def win(v):return np.lib.stride_tricks.sliding_window_view(np.r_[np.zeros(n-1),v],n)
        valid=win(blocked).max(1)==0
        for coef in [(0,.75,.10,.15),(.20,.40,.25,.15),(.3,.15,.4,.15),(.5,.2,.1,.2),(.5,.4,.1,0)]:
            s=np.stack([raw,tree,cal,votes/7],1)@coef
            for agg in ('mean','stable','sustain'):
                z=win(s)
                score=z.mean(1)
                if agg=='stable':score=score*.6+z.min(1)*.4
                if agg=='sustain':score=score*.7+z[:,-2:].mean(1)*.3
                arr=np.zeros((len(cal),14));arr[:,2]=score*valid
                for threshold in np.arange(.36,.77,.03):
                    r=test_events(A,arr,2,threshold,1)
                    if r['daily_FP']!=0:continue
                    out.append([r['TP'],r['FP'],round(r['median_cue_s'],3),n,coef,agg,round(threshold,2)])
    for tp in [30,31,32,33,34]:
        print(tp,sorted([a for a in out if a[0]>=tp],key=lambda a:(a[1],a[2]))[:3])
    Path('duration.json').write_text(json.dumps(out))
if __name__=='__main__':search()
