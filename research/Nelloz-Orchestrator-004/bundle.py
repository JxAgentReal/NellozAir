"""Isolated inference bundle. No Bluetooth, production paths, or OS command dispatch."""
from scaling import *
from collections import deque
def package():
    info=read('locked.json')
    name=info['best_new']
    group=info['ensembles'].get(name,[name])
    saved={}
    for k in group:
        path=OUT/(k+'.pt')
        assert info['hashes'][k]==sha(path)
        saved[k]=torch.load(path,weights_only=True,map_location='cpu')
    torch.save(dict(format_version=1,name=name,heads=saved,thresholds=info['thresholds'][name],classes=list(POSES),
                    reference_hash=read('frozen.json')['teacher'],feature_spec=cfg['input'],
                    validation_hash=info['results_sha256'],sample_rate=2000,bin_samples=128,
                    smoothing=(name=='SML-stable')),OUT/'Nelloz-004.pt')
class ResearchStream:
    """Supply consecutive spectra and one trailing 7x20 angle window per valid 64 ms decision.

    push_spectrum takes shape [5,8] for each complete EMG bin, from the first bin onward.
    predict takes an increasing start sample for the final 128-sample angle bin and requires
    spectra to have arrived through exactly that decision's newest complete EMG bin.
    Use a fresh instance or reset for each recording. No annotations or motion-stage IDs.
    """
    def __init__(self,path=OUT/'Nelloz-004.pt'):
        d=torch.load(path,weights_only=True,map_location='cpu')
        assert tuple(d['classes'])==POSES
        self.nets=[]
        for obj in d['heads'].values():
            net=ScaledHead(obj['widths'])
            net.load_state_dict(obj['state'])
            self.nets.append(net.eval())
        self.smooth=d['smoothing']
        self.thresholds=np.array(d['thresholds'])
        self.reset()
    def reset(self):
        self.base=[];self.env=deque(maxlen=5);self.bin=-1
        self.t=-1;self.history=deque();self.prev=deque(maxlen=2)
        self.sums=np.zeros((2,34),dtype='d');self.recent=deque()
    def push_spectrum(self,spectrum):
        assert spectrum.shape==(5,8)
        row=np.nan_to_num(spectrum[1:5].astype('e').astype('f').mean(0),nan=0.,posinf=4.,neginf=-5.).clip(-5.,4.)
        self.bin+=1
        if self.bin<15:
            self.base.append(row)
            if self.bin==14:self.mean=np.mean(self.base,axis=0)
        else:self.env.append(row-self.mean)
    @torch.inference_mode()
    def predict(self,sample,angles):
        assert angles.shape==(7,20) and sample>self.t and self.bin==sample//128 and len(self.env)==5
        a=angles.astype('e').astype('f')
        q,earlier,old=angles_to_hand(a[[-1,-3,-5]])
        dq=q-earlier
        e=self.env[-1]
        z=np.concatenate((q,q*q,np.abs(dq),e,e*e))
        blocks=[a.ravel(),q,dq,q-old,*[self.env[-i] for i in [1,2,3,5]]]
        for j,(queue,width) in enumerate([(self.recent,32),(self.history,192)]):
            queue.append((sample,z))
            self.sums[j]+=z
            while queue[0][0]<=sample-width*128:
                self.sums[j]-=queue.popleft()[1]
            stats=(self.sums[j]/len(queue)).astype('f')
            for pos,w in [(0,6),(18,8)]:
                sq=stats[pos+w:pos+w*2]
                sq[:]=np.sqrt(np.maximum(0,sq-stats[pos:pos+w]**2))
            blocks.append(stats)
        x=torch.from_numpy(np.concatenate(blocks).astype('e').astype('f')[None])
        p=torch.stack([net(x).sigmoid()[0] for net in self.nets]).mean(0).numpy()
        if self.t//128+1!=self.bin:self.prev.clear()
        out=p.copy()
        if self.smooth and len(self.prev)==2:
            idx=[0,1,2,3,4,5,6,10]
            out[idx]=(.6*p+.3*self.prev[-1]+.1*self.prev[-2])[idx]
        self.prev.append(p);self.t=sample
        return out
def check():
    torch.set_num_threads(1)
    stream=ResearchStream()
    name=read('locked.json')['best_new']
    p=np.load(OUT/('validation_'+name+'.npy'),mmap_mode='r')
    diffs=[];times=[];count=0
    for fn,user,start,n,_ in read('validation.json')['records'][:7]:
        with np.load(ARCH/'teacher-windows'/fn) as z:
            angles=z['angles'];at=z['frame']
        with np.load(ARCH/'features'/fn) as z:spec=z['emg'][:,:,::2]
        stream.reset()
        for i,sample in enumerate(at):
            tic=time.perf_counter_ns()
            while stream.bin<sample//128:stream.push_spectrum(spec[stream.bin+1])
            pred=stream.predict(int(sample),angles[i])
            times.append((time.perf_counter_ns()-tic)/1.e6)
            diffs.append(abs(pred-p[start+i]).max());count+=1
    assert max(diffs)<2e-5, max(diffs)
    res=dict(name=name,sha256=sha(OUT/'Nelloz-004.pt'),validation_rows=count,absolute_max_error=float(max(diffs)),
             one_thread_ms=dict(zip(['p50','p95','p99'],np.percentile(times[40:],[50,95,99]))),
             scope='Single-frame processing of cached spectra, causal feature statistics and selected classifier. Excludes radio, packet processing, signal filters, frozen pose encoder, 64 ms bin collection, holds and OS. First 40 frames excluded from timing.')
    write('stream_check.json',res);print(res)
if __name__=='__main__':package();check()
