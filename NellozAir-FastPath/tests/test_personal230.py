import unittest
from unittest.mock import Mock,patch
from nelloz.personal import Personal
from nelloz.hand_pose import HandCommands

class Routing230(unittest.TestCase):
    def setUp(self):
        with patch.object(Personal,"worker"):
            self.p=Personal()
            self.p.thread.join()
        self.p.modern=True
        self.p.diag_until=0
        self.p.signal_success=Mock()
        self.desktop=Mock()
        self.desktop.edit_target.return_value=(1,3)
        self.desktop.focus.return_value=(1,4)
        self.desktop.copy_selected.return_value=(1,3)
        self.desktop.copy_result.return_value=4
        self.desktop.clipboard_changed.return_value=False
        self.contacts=Mock(pressed_at=None,middle_pressed=False,scroll_started=None,last_edge=0,roll_up=True)
        self.sent=[]
        self.cmd=HandCommands(self.sent.append)
        self.n=0
    def tick(self,pose,label='-'):
        t=1+self.n*.125
        self.n+=1
        self.p.out.put((self.p.serial,t,label,pose,.95,(.98,)*6))
        self.p.route(dict(sequence=self.n,values=[0]*128),t,self.cmd,self.contacts,self.desktop)
    def test_idle_discards_evidence_and_unconfirmed_specialist(self):
        for pose in ['grip']*9+['peace']*6+['everyday']*4+['point']*4:self.tick(pose)
        self.desktop.copy_selected.assert_not_called()
        self.desktop.cut_confirmed_text.assert_not_called()
        self.assertFalse(self.sent)
    def test_copy_then_paste(self):
        for pose in ('grip','spread'):
            for _ in range(4):self.tick(pose)
            self.tick(pose,pose)
            for _ in range(6):self.tick('everyday')
        self.desktop.copy_selected.assert_called_once()
        self.desktop.paste_clipboard.assert_called_once_with(4)
    def test_no_cut_after_target_change(self):
        for i in range(4):
            self.desktop.edit_target.return_value=(1,i)
            self.tick('peace','peace' if i==3 else '-')
        self.tick('everyday')
        self.desktop.cut_confirmed_text.assert_not_called()
        for _ in range(4):self.tick('peace')
        self.tick('peace','peace')
        self.desktop.cut_confirmed_text.assert_called_once_with((1,3))
        self.assertFalse(self.sent)
    def test_scroll_and_stale_answers(self):
        serial=self.p.serial
        self.contacts.scroll_started=1
        self.tick('wiggle','wiggle')
        self.assertGreater(self.p.minimum,serial)
        self.contacts.scroll_started=None
        self.tick('point','point')
        self.tick('everyday')
        self.p.out.put((serial,1.375,'middle-snap','middle-snap',.99,(.9,)*6))
        self.tick('everyday')
        self.assertFalse(self.sent)
        self.tick('middle-snap','middle-snap')
        self.assertEqual(self.sent,['undo'])
    def test_signal_gap_flushes_armed_clipboard(self):
        self.tick('grip','grip')
        self.n+=1
        for _ in range(7):self.tick('grip')
        self.desktop.copy_selected.assert_not_called()
    def test_continuations_only_with_live_prefix(self):
        self.tick('two')
        self.tick('two')
        self.tick('one','one')
        for pose in ['two','two','three','three']:self.tick(pose)
        self.assertEqual(self.sent,['screenshot'])
    def test_legacy_fallback(self):
        with patch('nelloz.personal.Path.is_file',autospec=True,side_effect=lambda path:path.parent.name=='command230'),patch.object(self.p,'serve',side_effect=[RuntimeError('test'),None]) as run:
            self.p.worker()
            self.assertEqual([x.args[1] for x in run.call_args_list],['command230','grip68'])
            self.assertFalse(self.p.modern)

    def test_260_first(self):
        with patch('nelloz.personal.Path.is_file',return_value=True),patch.object(self.p,'serve') as run:
            self.p.worker()
            self.assertEqual([x.args[1] for x in run.call_args_list],['focus260'])
            self.assertTrue(self.p.modern)

    def test_260_falls_back_to_230(self):
        with patch('nelloz.personal.Path.is_file',return_value=True),patch.object(self.p,'serve',side_effect=[RuntimeError('test'),None]) as run:
            self.p.worker()
            self.assertEqual([x.args[1] for x in run.call_args_list],['focus260','command230'])
            self.assertTrue(self.p.modern)
            self.assertGreater(self.p.minimum,self.p.serial)
