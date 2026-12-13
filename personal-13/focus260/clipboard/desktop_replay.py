"""Run Windows safety guards with a fake desktop. Never inject mouse, clipboard or keyboard actions."""
from pathlib import Path
import sys,json
from unittest.mock import patch,Mock
d=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(d.parents[1]/'NellozAir-FastPath'))
from nelloz.personal import Personal
from nelloz.hand_pose import HandCommands
ticks=json.loads((d/'worker-ticks.json').read_text())
def run(mode):
    with patch.object(Personal,'worker'):
        p=Personal()
        p.thread.join()
    p.modern=p.focus260=True
    p.diag_until=0
    p.signal_success=Mock()
    actions=[]
    cmd=HandCommands(lambda action: actions.append([i,action]))
    desktop=Mock()
    desktop.edit_target.return_value=(1,3)
    desktop.focus.return_value=(1,4)
    desktop.clipboard_changed.return_value=False
    def mark(name,output):
        def fake(*args,**kwargs):
            actions.append([i,name])
            return output
        return fake
    desktop.copy_selected.side_effect=mark('copy',1)
    desktop.copy_result.return_value=5
    desktop.paste_clipboard.side_effect=mark('paste',True)
    desktop.cut_confirmed_text.side_effect=mark('cut',True)
    contact=Mock(pressed_at=None,middle_pressed=False,scroll_started=None,last_edge=-1e30,roll_up=True)
    if mode=='scroll':contact.scroll_started=0.
    if mode=='no-selection':desktop.edit_target.return_value=None
    last=None
    for i,(key,t,label,pose,q,aux,cost) in enumerate(ticks):
        if last!=key:
            p.clear()
            cmd.clear()
            last=key
        if mode=='targets':
            # Exercise each proposal independently in an eligible target.
            # No changes to the underlying signal, timing, prediction or confidence.
            if pose=='spread' and (i==0 or ticks[i-1][3]!='spread'):p.copied=(5,t+25)
            if pose=='grip' and (i==0 or ticks[i-1][3]!='grip'):p.copied=None
        cmd.tick(t)
        p.out.put((p.serial,t,label,pose,q,aux))
        p.route({'sequence':i,'values':[0]*128},t,cmd,contact,desktop)
    return actions
tests={mode:run(mode) for mode in ('targets','no-selection','scroll')}
assert not tests['scroll']
assert not any(k in ('copy','cut','paste') for i,k in tests['no-selection'])
print(tests)
(d/'clipboard/desktop-simulated.json').write_text(json.dumps(tests,indent=2))
