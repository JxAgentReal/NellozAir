import capture_windows,json,sys,struct,subprocess
from unittest.mock import patch,Mock
from nelloz.personal import Personal
from nelloz.fist import load_fist_profile,TRANSFER_PROFILE
from types import SimpleNamespace as NS
from pathlib import Path
root=Path(sys.argv[1])
with patch.object(Personal,"worker"):
 p=Personal(load_fist_profile(TRANSFER_PROFILE))
 p.thread.join()
p.signal_success=lambda m,h:log.append(h)
d=NS(edit_target=lambda **kw:i==0,focus=lambda:i==1,copy_selected=lambda:1 if i==0 else None,copy_result=lambda t:2,paste_clipboard=lambda s:i==1 and s==2)
c=NS(pressed_at=None,middle_pressed=False,scroll_started=None,last_edge=0,roll_up=False)
commands=Mock(taps=[],count=None,contacts=set())
d.clipboard_changed=lambda seq:False
d.cut_confirmed_text=lambda target:False
with subprocess.Popen(['../personal-13/.venv/Scripts/python.exe','-B','-u','../personal-13/grip68/live.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as w:
 assert w.stdout.readline().strip()==b'ready'
 def feed(e,t):
    result=Personal.feed(p,e,t)
    if not p.jobs.empty():
        serial,stamp,raw=p.jobs.get()
        w.stdin.write(struct.pack('<Qd',serial,stamp)+raw)
        w.stdin.flush()
        label,pose,conf,*aux=w.stdout.readline().decode().split()
        p.out.put((serial,stamp,label,pose,float(conf),tuple(map(float,aux))))
    return result
 p.feed=feed
 results=[]
 for f in root.glob('*.json'):
    a=json.loads(f.read_bytes())
    if a.get('state')!='confirmed' or len(a.get('cues',[]))<13:continue
    if not all(any(t['id']==k and t['confirmed'] for t in a['cues']) for k in ('grip','spread')):continue
    rows=list(map(json.loads,(root/a['stream']).read_bytes().splitlines()))
    log=[];p.clear();ix=[]
    p.diag_until=0
    for i,k in enumerate(('grip','spread')):
        cue=next(t for t in a['cues'] if t['id']==k)
        start=cue['timing']['first_sample_band_us']
        for r in rows:
            if 0<=r['band_timestamp_us']-start<2900000:
                p.route(dict(sequence=r['sequence'],values=sum(r['samples'],[])),100+i*4+(r['band_timestamp_us']-start)/1e6,commands,c,d)
        ix.append(log.copy())
    results.append(ix)
 print('training replay, two isolated clips, mocked OS',len(results),sum(x==[740] for x,y in results),sum(x==[740] and y==[740,1100] for x,y in results),flush=True)
 w.stdin.close()
