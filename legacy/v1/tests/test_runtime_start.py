import argparse
import sys
import time
import unittest
from unittest.mock import Mock, patch

from nelloz import cli
from nelloz.band import BandError


@unittest.skipUnless(sys.platform == "win32", "Windows runtime")
class RuntimeStartupTest(unittest.TestCase):
    def setUp(self):
        self.args = argparse.Namespace(mouse_only=False, lfm_dir=None, fist_profile=None,
                                       profile=None, direct=False, cursor_size=48, gain=32,
                                       invert_y=False, word_pause=.52)
        self.band = Mock()
        self.desktop = Mock()
        self.desktop.focus.return_value = None
        self.desktop.hotkey.return_value = None
        self.enterContext(patch.object(sys, "stdin", None))
        window = self.enterContext(patch("nelloz.windows.Desktop"))
        window.return_value.__enter__.return_value = self.desktop
        self.enterContext(patch.dict(sys.modules, {"wordfreq": Mock()}))
        self.word_output = self.enterContext(patch.object(cli, "WordOutput")).return_value
        self.word_output.startup = None
        self.model = self.enterContext(patch.object(cli, "LocalLFM")).return_value

    def test_connection_failure_keeps_model_process_off(self):
        self.band.start.side_effect = BandError("Adapter unavailable")
        with self.assertRaises(BandError):
            cli.run(self.band, self.args)
        self.model.start.assert_not_called()
        self.model.close.assert_called_once()

    def test_connection_starts_model_only_after_a_live_packet(self):
        now = time.monotonic()

        def events():
            yield now, {"type": "connected"}
            self.model.start.assert_not_called()
            yield now, {"type": "orientation", "at": 1, "values": [1, 0, 0, 0]}
            self.model.start.assert_called_once()
            raise EOFError

        self.band.receive.side_effect = events()
        with self.assertRaises(BandError):
            cli.run(self.band, self.args)
        self.word_output.use_model.assert_called_once_with(self.model)
        self.model.close.assert_called_once()
