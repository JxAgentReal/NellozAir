"""Logged scores with mock Windows targets. The original log is downsampled and lacks subsecond timestamps."""
import sys,json,ast
from pathlib import Path
from unittest.mock import Mock,patch
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[2]/'NellozAir-FastPath'))
from nelloz.personal import Personal
from nelloz.hand_pose import HandCommands
def replay(new,selection):
    with patch.object(Personal,'worker'):
        p=Personal()
        p.thread.join()
    p.focus260=new;p.modern=True;p.diag_until=0;p.signal_success=Mock()
    cmd=HandCommands(Mock())
    d=Mock()
    d.edit_target.return_value=(1,3) if selection else None
    d.focus.return_value=(2,4)
    d.copy_selected.return_value=(1,2)
    d.copy_result.return_value=3
    d.clipboard_changed.return_value=False
    d.paste_clipboard.return_value=True
    contact=Mock(pressed_at=None,middle_pressed=False,scroll_started=None,last_edge=0,roll_up=True)
    for i,line in enumerate((here/'attempt.log').read_text().splitlines()):
        if not line.startswith('14:56:'):continue
        row=line.split()
        stamp=1+i*.25
        p.out.put((p.serial,stamp,row[2],row[3],float(row[4]),ast.literal_eval(line.split('Fusion ')[1])))
        p.route({'sequence':i,'values':[0]*128},stamp,cmd,contact,d)
    return [d.copy_selected.call_count,d.paste_clipboard.call_count,d.cut_confirmed_text.call_count]
runs={key:replay(*v) for key,v in {'old_with_selection':(False,True),'new_with_selection':(True,True),'new_without_selection':(True,False)}.items()}
print(runs)
assert runs==dict(old_with_selection=[0,0,0],new_with_selection=[1,1,0],new_without_selection=[0,0,0])
(here/'result.json').write_text(json.dumps(runs))

