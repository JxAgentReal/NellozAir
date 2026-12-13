"""Exercise this laptop's scheduled launcher without touching its adapter or task."""
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


launcher = Path(__file__).resolve().parents[2] / "nelloz-autostart.py"


@unittest.skipUnless(launcher.is_file(), "Local launcher required")
class LocalBlueZ(unittest.TestCase):
    def test_direct_reconnect_without_usb_churn(self):
        with patch.object(sys, "path", sys.path.copy()):
            serve = runpy.run_path(str(launcher))["serve_bluez"]
        events = []
        class Host:
            def __init__(self, *args, **kwargs):
                self.args, self.options = args, kwargs
            def prepare_host(self):
                events.append("attach")
                self.prepared = object()
            def __enter__(self):
                return self
            def __exit__(self, *args):
                events.append("release" if hasattr(self, "prepared") else "closed")
        class Band(Host):
            live_since = None
        def run(band, args):
            self.assertTrue(band.bluez_studio)
            self.assertEqual(len(band.args), 2)
            self.assertIsNotNone(band.options["prepared"])
            events.append("run")
            if events.count("run") == 1:
                raise RuntimeError("timeout")
            if events.count("run") == 2:
                band.live_since = 1
                raise EOFError
        with patch("time.sleep"), patch.dict(serve.__globals__, {"configuration":lambda:dict(distro="Lab",user="tester",usb="8087:0037",name="Meta Band ABCDEF")}):
            serve(Host, Band, run, None, None, lambda: events.count("run") >= 3)
        self.assertEqual(events, ["attach", "run", "closed", "run", "closed", "run", "closed", "release"])

    def test_actual_bridge_command(self):
        with patch.object(sys, "path", sys.path.copy()):
            runpy.run_path(str(launcher))
            from capture_windows import CaptureBand
            from nelloz.cli import run
            band = CaptureBand("NeuralBandLab", "bandlab")
            band.bluez_studio = True
            with patch.object(band, "linux_path", return_value="/helper"):
                command = band.bridge_command(["env", "bun", "bridge"])
            self.assertIn("FASTPATH_BLUEZ_STUDIO=1", command)
            self.assertNotIn("FASTPATH_V1_HANDOFF=1", command)
            self.assertNotIn("--pair", command)
            self.assertNotIn("--direct", command)
            self.assertTrue(callable(run))
