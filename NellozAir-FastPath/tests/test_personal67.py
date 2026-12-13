import unittest
from unittest.mock import Mock,patch
from nelloz.personal import Personal

class ClipboardTests(unittest.TestCase):
    def setUp(self):
        with patch.object(Personal,"worker"):
            self.p=Personal()
            self.p.thread.join()
        self.p.signal_success=Mock()
        self.p.diag_until=0
        self.desktop=Mock()
        self.desktop.copy_selected.return_value=(1,3)
        self.desktop.copy_result.return_value=4
        self.contacts=Mock(pressed_at=None,middle_pressed=False,scroll_started=None,last_edge=0)

    def packet(self,n,t):
        self.p.route(dict(sequence=n,values=[0]*128),t,Mock(),self.contacts,self.desktop)

    def test_gap_and_retry(self):
        self.p.clipboard_action("grip",1,self.desktop)
        self.packet(1,1.1)
        self.packet(4,1.2)
        self.desktop.paste_clipboard.side_effect=[False,True]
        for t in (2,3,4):self.p.clipboard_action("spread",t,self.desktop)
        self.assertEqual(self.desktop.paste_clipboard.call_count,2)
        self.desktop.paste_clipboard.assert_called_with(4)
        self.assertEqual(self.p.signal_success.call_count,2)

    def test_peace_logged_sequence_and_cooldown(self):
        commands=Mock(taps=[],contacts=set(),count=None)
        self.desktop.edit_target.return_value=(1,2)
        for i,q in enumerate([.4624,.494,.5369,.3892]*6):
            self.p.contextual(1+i*.25,'peace',q,self.desktop,commands)
        self.desktop.cut_confirmed_text.assert_called_once_with((1,2))

    def test_peace_rejects_spike_focus_change_and_no_selection(self):
        commands=Mock(taps=[],contacts=set(),count=None)
        for i in range(12):
            self.desktop.edit_target.return_value=None if i<4 else (1,i//2)
            self.p.contextual(1+i*.125,'peace',.9,self.desktop,commands)
        for i,q in enumerate([.31,.31,.8,.31]):
            self.p.contextual(4+i*.125,'peace',q,self.desktop,commands)
        self.desktop.cut_confirmed_text.assert_not_called()

    def test_clipboard_changed_releases_copy(self):
        self.p.copied=(4,25)
        self.desktop.clipboard_changed.return_value=True
        self.packet(1,1)
        self.assertIsNone(self.p.copied)

    def test_selected_fist_overrides_everyday_once(self):
        self.p.profile=Mock()
        self.p.extractor=Mock()
        self.p.profile.classify.return_value="fist"
        self.p.feed=Mock(return_value=('-','everyday',.52))
        for i in range(15):self.packet(i,1+i*.064)
        self.desktop.copy_selected.assert_called_once()
        self.p.profile.classify.return_value="open"
        for i in range(15,26):self.packet(i,1+i*.064)
        self.desktop.paste_clipboard.assert_called_once_with(4)

    def test_specialist_does_not_override_competing_gestures(self):
        self.p.profile=Mock()
        self.p.extractor=Mock()
        self.p.profile.classify.return_value="fist"
        for k in ('peace','wiggle','middle-snap'):
            self.p.feed=Mock(return_value=('-',k,.48))
            for i in range(16):self.packet(i,1+i*.064)
        self.desktop.copy_selected.assert_not_called()

    def test_forty_percent_peace(self):
        commands=Mock(taps=[],contacts=set(),count=None)
        self.desktop.edit_target.return_value=(1,2)
        for i,q in enumerate([.39,.42,.41,.42]):
            self.p.contextual(1+i*.125,'peace',q,self.desktop,commands)
        self.desktop.cut_confirmed_text.assert_called_once_with((1,2))

    def test_fusion_handles_runner_up_and_exactly_one_paste(self):
        cmd=Mock(taps=[],contacts=set(),count=None)
        self.p.feed=Mock(return_value=('-','everyday',.4))
        self.p.aux=(.8,.01,.88,.01,.32,.01)
        def send(i):
            self.p.route({},2+i*.125,cmd,self.contacts,self.desktop)
        for i in range(10):send(i)
        self.desktop.copy_selected.assert_called_once()
        self.p.aux=(.01,.8,.01,.8,.01,.3)
        for i in range(10,20):send(i)
        self.desktop.paste_clipboard.assert_called_once_with(4)

    def test_fusion_contact_and_focus_change_cancel(self):
        cmd=Mock(taps=[],contacts=set(),count=None)
        self.p.feed=Mock(return_value=('grip','grip',.95))
        self.p.aux=(.98,0,.92,0,.95,0)
        for i in range(12):
            self.desktop.edit_target.return_value=(1,i//2)
            self.p.route({},2+i*.125,cmd,self.contacts,self.desktop)
        self.contacts.middle_pressed=True
        for i in range(12,18):
            self.p.route({},2+i*.125,cmd,self.contacts,self.desktop)
        self.desktop.copy_selected.assert_not_called()

    def test_fusion_weak_short_strong_held(self):
        cmd=Mock(taps=[],contacts=set(),count=None)
        self.p.aux=(.25,.01,.1,.01,.72,0)
        for t in (1,1.125,1.25):
            self.p.paired(t,self.desktop,cmd,'grip',.72)
        self.desktop.copy_selected.assert_called_once()

    def test_fusion_competing_pose_clears(self):
        cmd=Mock(taps=[],contacts=set(),count=None)
        self.p.aux=(.8,0,.95,0,.4,0)
        for t in (1,1.125,1.25,1.375):
            self.p.paired(t,self.desktop,cmd,'peace',.56)
        self.desktop.copy_selected.assert_not_called()

    def test_no_paste_after_pause_or_timeout(self):
        self.p.copied=(4,10)
        self.p.clipboard_action("spread",11,self.desktop)
        self.p.copied=(4,20)
        self.p.clear()
        self.p.clipboard_action("spread",12,self.desktop)
        self.desktop.paste_clipboard.assert_not_called()

    def test_specialist_requires_agreement_and_respects_click(self):
        self.p.profile=Mock()
        self.p.extractor=Mock()
        self.p.profile.classify.return_value="fist"
        self.contacts.middle_pressed=True
        for i in range(4):self.packet(i,i+1)
        self.desktop.copy_selected.assert_not_called()
        self.contacts.middle_pressed=False
        for i in range(4,8):self.packet(i,i+1)
        self.desktop.copy_selected.assert_not_called()
        self.p.feed=Mock(return_value=('-','grip',.65))
        self.packet(8,9)
        self.packet(9,9.125)
        self.desktop.copy_selected.assert_called_once()

    def test_selected_low_confidence_grip_then_open(self):
        self.p.profile=Mock()
        self.p.extractor=Mock()
        self.p.profile.classify.return_value="fist"
        self.p.feed=Mock(return_value=('-','grip',.36))
        self.desktop.edit_target.return_value=None
        for i in range(5):self.packet(i,1+i*.065)
        self.desktop.copy_selected.assert_not_called()
        self.desktop.edit_target.return_value=(1,2)
        self.packet(5,1.4)
        self.packet(6,1.5)
        self.desktop.copy_selected.assert_called_once()
        self.p.profile.classify.return_value="open"
        self.p.feed.return_value=('-','everyday',.53)
        for i in range(7,14):self.packet(i,2+i*.065)
        self.desktop.paste_clipboard.assert_called_once_with(4)
