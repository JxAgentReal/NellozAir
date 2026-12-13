import os
import json
from argparse import Namespace
import runpy
import struct
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from nelloz.fastpath import ClockMap, Trace, clock_sample, summary


class DiscoveryTest(unittest.TestCase):
    def test_studio_waits_for_emg_before_asking_for_handwriting(self):
        from nelloz.studio_capture import capture

        class FakeBand:
            emitted_emg = False
            done = False
            request_sent = False

            def start(self, **streams):
                assert streams == {"handwriting": True, "emg": True, "direct": False}
                self.events = iter([
                    {"type": "connected"},
                    {"type": "emg", "values": list(range(128)), "sequence": 3, "at": 6000},
                    {"type": "scores", "scores": [0.0] * 100},
                ])

            def receive(self, _):
                event = next(self.events)
                self.emitted_emg |= event["type"] == "emg"
                self.done = event["type"] == "scores"
                return time.monotonic(), event

            def send(self, command):
                assert self.emitted_emg and command == "writing-on"
                self.request_sent = True

        with tempfile.TemporaryDirectory() as directory:
            recorder = FakeBand()
            capture(recorder, directory, seconds=None, stop_requested=lambda: recorder.done)
            samples = json.loads(next(Path(directory).glob("*.samples.jsonl")).read_text())
            writing = json.loads(next(Path(directory).glob("*.scores.jsonl")).read_text())
            self.assertTrue(recorder.request_sent)
            self.assertEqual(samples["sequence"], 3)
            self.assertEqual(samples["samples"], [list(range(i, i + 8)) for i in range(0, 128, 8)])
            self.assertEqual(len(writing["scores"]), 100)

    def test_v1_handoff_waits_for_windows_before_starting_the_wsl_bridge(self):
        from capture_windows import capture
        args = Namespace(legacy_dir=Path("."), distro="test", user="test", usb="8087:0037",
                         firmware=None, name="Meta Band 000Z", address=None, v1_handoff=True, editing=False,
                         reset_adapter=False, direct=False, seconds=5)
        steps = []
        with patch("capture_windows.Band") as host, patch("capture_windows.wait_on_windows") as watch, \
                patch("capture_windows.CaptureBand") as capture_band, patch("capture_windows.run") as run:
            host.return_value.__enter__.return_value.prepare_wsl.side_effect = lambda: steps.append("prepare") or "host"
            watch.side_effect = lambda _: steps.append("windows")
            run.side_effect = lambda *_: steps.append("run")
            capture(args, "unused")
        self.assertEqual(steps, ["prepare", "windows", "run"])
        self.assertEqual(capture_band.call_args.kwargs["prepared"], "host")
        self.assertEqual(capture_band.call_args.kwargs["scan_seconds"], 12)
        self.assertTrue(capture_band.return_value.__enter__.return_value.windows_handoff)

    def test_agent_service_requires_the_exact_existing_bond(self):
        helper = Path(__file__).resolve().parents[1] / "bridge/src/bonded-connect.py"
        permits = runpy.run_path(str(helper))["permits_service"]
        self.assertTrue(permits("/selected", "/selected", {"Bonded": True}))
        self.assertTrue(permits("/selected", "/selected", {"Paired": True}))
        self.assertFalse(permits("/selected", "/other", {"Bonded": True}))
        self.assertFalse(permits("/selected", "/selected", {"Connected": True}))

    def test_controller_flags_gate_discovery_and_ignore_scan_responses(self):
        helpers = Path(__file__).resolve().parents[1] / "bridge/src"
        decode = runpy.run_path(str(helpers / "connectable-launch.py"))["decode_found"]
        report_type = runpy.run_path(str(helpers / "fresh-advertisement.py"))["ConnectableReports"]
        address = "00:11:22:33:44:55"
        wire_address = bytes.fromhex(address.replace(":", ""))[::-1]

        def packet(flags):
            body = struct.pack("<6sBbIH", wire_address, 1, -60, flags, 0)
            return struct.pack("<HHH", 0x0012, 1, len(body)) + body

        reports = report_type("/org/bluez/hci1")
        self.assertIsNone(decode(packet(1 << 5)))
        self.assertIsNone(decode(packet(0)[:-1]))
        self.assertEqual(reports.observe(decode(packet(1 << 2)), 1.0), address)
        self.assertFalse(reports.ready((address,), 1.1))
        reports.observe(decode(packet(0)), 1.2)
        self.assertTrue(reports.ready((address,), 1.3))
        self.assertFalse(reports.ready((address,), 2.8))
        self.assertIsNone(report_type("/org/bluez/hci0").observe(decode(packet(0)), 1.2))

    def test_only_live_advertisements_count_even_if_rssi_does_not_change(self):
        helper = Path(__file__).resolve().parents[1] / "bridge/src/fresh-advertisement.py"
        tracker = runpy.run_path(str(helper))["Advertisements"]("/org/bluez/hci0", "00:11:22:33:44:55", "Meta Band ABCD")
        known = "/org/bluez/hci0/dev_00_11_22_33_44_55"
        same = {"Address": "00:11:22:33:44:55", "RSSI": -64, "Name": "Meta Band ABCD"}
        self.assertIsNone(tracker.update(known, same))
        self.assertIsNone(tracker.update(known, {"Connected": False}, live=True))
        self.assertEqual(tracker.update(known, {"RSSI": -64}, live=True)["path"], known)
        other = "/org/bluez/hci0/dev_00_11_22_33_44_66"
        self.assertIsNone(tracker.update(other, dict(same, Address="00:11:22:33:44:66",
                                                     Name="Other ABCD"), live=True))
        self.assertEqual(tracker.update(other, {"Name": "Meta Band ABCD", "ServiceData": {}},
                                        live=True)["device"]["address"], "00:11:22:33:44:66")
        self.assertIsNone(tracker.update(known.replace("hci0", "hci1"), same, live=True))

        tracker.require_bond = True
        self.assertIsNone(tracker.update(other, {"RSSI": -64, "Paired": False}, live=True))
        tracker.update(other, {"Bonded": True}, live=True)
        self.assertEqual(tracker.update(other, {"RSSI": -64}, live=True)["path"], other)


class TimingTest(unittest.TestCase):
    def test_round_trip_maps_time_without_using_wall_clock(self):
        self.assertEqual(clock_sample(1010, 15, 20, 1030), (17, 1002, 8))
        self.assertIsNone(clock_sample(1010, 15, 40, 1030))
        model = ClockMap([(17, 1002, 8), (18, 990, 25), (2_000_000_017, 1004, 8)])
        self.assertEqual(len(model.anchors), 2)
        self.assertEqual(model.translate(1_000_000_017), (1_000_001_020, 10))

    def test_reports_distinct_native_apis_and_deduplicates_packet_stages(self):
        tracer = Trace("unused")
        tracer.clock_probes = [(240, 1_000, 10)]
        row = dict(packet=4, kind="orientation", rx=100, dispatch=110, decryptStart=120,
                   decryptEnd=145, cryptoNs=20, decoded=160, bridgeStart=161, payloadReady=170,
                   emit=200, windows_rx=1210, enqueue=1220, dequeue=1230, process_start=1240,
                   process_end=1300, native=[("sendinput", 1250, 1270, 2, 2)])
        tracer.rows = [row, {**row, "native": [("setcursorpos", 1250, 1270, 1, 1)]}]
        result = tracer.report()
        stages = result["stages"]
        self.assertEqual(stages["authenticated_decryption"]["count"], 1)
        self.assertEqual(stages["windows_queue"]["count"], 2)
        self.assertEqual(stages["l2cap_to_sendinput_return"]["max"], .000170)
        self.assertEqual(stages["l2cap_to_setcursorpos_return"]["max"], .000170)
        self.assertEqual(summary([i * 1_000_000 for i in range(1, 101)])["p99"], 99)

    @unittest.skipUnless(os.name == "nt", "Windows handle semantics")
    def test_existing_stop_marker_is_untouched(self):
        from capture_windows import StopLease
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nelloz-auto.stop"
            path.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                with StopLease(path):
                    self.fail("An existing marker must remain owned by its creator")
            self.assertEqual(path.read_bytes(), b"existing")

    @unittest.skipUnless(os.name == "nt", "Windows handle semantics")
    def test_kernel_removes_legacy_marker_on_process_termination(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nelloz-auto.stop"
            command = (
                "import sys,time; from pathlib import Path; from capture_windows import StopLease\n"
                "with StopLease(Path(sys.argv[1])):\n"
                " print('ready',flush=True); time.sleep(20)"
            )
            with subprocess.Popen([sys.executable, "-B", "-c", command, str(path)],
                                  stdout=subprocess.PIPE, text=True) as child:
                try:
                    self.assertEqual(child.stdout.readline().strip(), "ready")
                    self.assertTrue(path.is_file())
                    child.kill()
                    child.wait(4)
                    for _ in range(50):
                        if not path.exists():
                            break
                        time.sleep(.02)
                    self.assertFalse(path.exists())
                finally:
                    if child.poll() is None:
                        child.kill()
