import unittest
from unittest.mock import Mock,patch
from types import SimpleNamespace
import sys
from nelloz.personal import Personal
from nelloz.hand_pose import HandCommands

class Clipboard260(unittest.TestCase):
    def setUp(self):
        with patch.object(Personal,"worker"):
            self.p=Personal()
            self.p.thread.join()
        self.p.modern=self.p.focus260=True
        self.p.diag_until=0
        self.p.signal_success=Mock()
        self.cmd=HandCommands(Mock())
        self.d=Mock()
        self.d.edit_target.return_value=(1,3)
        self.d.focus.return_value=(2,4)
        self.d.copy_selected.return_value=(1,5)
        self.d.copy_result.return_value=6
        self.d.clipboard_changed.return_value=False
        self.d.paste_clipboard.return_value=True
        self.c=Mock(pressed_at=None,middle_pressed=False,scroll_started=None,last_edge=0,roll_up=True)
        self.i=0
    def tick(self,pose,label='-',q=.97,aux=(.0,.0,.42,.42,.1,.1),dt=.125):
        self.i+=1
        t=1+self.i*dt
        self.p.out.put((self.p.serial,t,label,pose,q,aux))
        self.p.route(dict(sequence=self.i,values=[0]*128),t,self.cmd,self.c,self.d)
    def repeat(self,pose,n=6,**kw):
        for _ in range(n):self.tick(pose,**kw)
    def test_confirm_on_hold_when_onset_missing(self):
        self.repeat('grip',8)
        self.repeat('spread',8)
        self.d.copy_selected.assert_called_once_with(expected=(1,3))
        self.d.paste_clipboard.assert_called_once_with(6,expected=(2,4))
    def test_no_selection_or_confirmation(self):
        self.d.edit_target.return_value=None
        self.repeat('grip')
        self.repeat('spread')
        self.d.copy_selected.assert_not_called()
        self.d.paste_clipboard.assert_not_called()
    def test_hold_needs_corroboration(self):
        self.repeat('grip',aux=(0,)*6)
        self.repeat('grip',q=.70)
        self.d.copy_selected.assert_not_called()
    def test_unstable_target(self):
        for i in range(10):
            self.d.edit_target.return_value=(1,i)
            self.tick('grip')
        self.d.copy_selected.assert_not_called()
    def test_clipboard_changed(self):
        self.repeat('grip')
        self.d.clipboard_changed.return_value=True
        self.repeat('everyday',20)
        self.repeat('spread')
        self.d.paste_clipboard.assert_not_called()
    def test_no_paste_until_copy(self):
        self.d.copy_result.return_value=None
        self.repeat('grip')
        self.repeat('spread',12)
        self.d.paste_clipboard.assert_not_called()
    def test_scroll_and_interruption(self):
        self.repeat('grip',2)
        self.c.scroll_started=1
        self.repeat('grip')
        self.c.scroll_started=None
        self.tick('grip')
        self.d.copy_selected.assert_not_called()
    def test_ambiguous_grip_to_peace(self):
        self.tick('grip',q=.53)
        self.repeat('peace',5,label='peace')
        self.d.cut_confirmed_text.assert_not_called()
        self.repeat('everyday',10)
        self.repeat('peace',6,label='peace')
        self.d.cut_confirmed_text.assert_called_once()

@unittest.skipUnless(sys.platform=="win32","Windows")
class WindowsTargets(unittest.TestCase):
    def setUp(self):
        from nelloz.windows import FocusMonitor,Desktop
        self.m=FocusMonitor.__new__(FocusMonitor)
        self.m.ui=SimpleNamespace(PatternId=SimpleNamespace(TextPattern=1,SelectionPattern=2,SelectionItemPattern=3),TextPatternRangeEndpoint=SimpleNamespace(Start=0,End=1))
        self.d=Desktop.__new__(Desktop)
        self.d.monitor=Mock()
        self.d.clipboard_shortcut=Mock()
    def test_browser_text_ancestor(self):
        span=Mock()
        span.textRange.CompareEndpoints.return_value=-1
        text=Mock()
        text.GetSelection.return_value=[span]
        node=SimpleNamespace(IsPassword=False,IsEnabled=True,ControlTypeName="DocumentControl",GetPattern=lambda p:text if p==1 else None)
        for _ in range(4):
            node=SimpleNamespace(IsPassword=False,IsEnabled=True,ControlTypeName="TextControl",GetPattern=lambda p:None,GetParentControl=lambda parent=node:parent)
        self.assertTrue(self.m.has_selection(node))
        span.textRange.CompareEndpoints.return_value=0
        self.assertFalse(self.m.has_selection(node))
        span.textRange.CompareEndpoints.return_value=-1
        node.IsPassword=True
        self.assertFalse(self.m.has_selection(node))
    def test_recheck_at_dispatch(self):
        self.d.monitor.current_edit.return_value=(1,2)
        self.d.monitor.current.return_value=(1,2)
        self.assertFalse(self.d.copy_selected(expected=(1,3)))
        self.assertFalse(self.d.paste_clipboard(9,expected=(1,3)))
        self.d.clipboard_shortcut.assert_not_called()

