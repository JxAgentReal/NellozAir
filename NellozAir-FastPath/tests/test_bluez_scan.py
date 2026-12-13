"""Exercise the actual discovery helper against BlueZ interfaces on a private D-Bus."""
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
ADAPTER = "/org/bluez/hci0"
DEVICE = "org.bluez.Device1"
ADDRESS = "00:11:22:33:44:55"
OTHER_ADDRESS = "00:11:22:33:44:66"


def exercise():
    import dbus
    import dbus.service
    from dbus.mainloop.glib import DBusGMainLoop
    from gi.repository import GLib

    os.environ["DBUS_SYSTEM_BUS_ADDRESS"] = os.environ["DBUS_SESSION_BUS_ADDRESS"]
    DBusGMainLoop(set_as_default=True)
    bus = dbus.service.BusName("org.bluez", bus=dbus.SessionBus())
    events = []
    loop = GLib.MainLoop()
    discovering = False

    class Controller(dbus.service.Object):
        @dbus.service.method("org.freedesktop.DBus.Properties", in_signature="ss", out_signature="v")
        def Get(self, interface, key):
            assert key == "Discovering"
            return dbus.Boolean(discovering)

        @dbus.service.method("org.bluez.Adapter1", in_signature="a{sv}")
        def SetDiscoveryFilter(self, filters):
            events.append(("filter", str(filters["Transport"])))

        @dbus.service.method("org.bluez.Adapter1")
        def StartDiscovery(self):
            nonlocal discovering
            discovering = True
            events.append("start")
            GLib.timeout_add(60, other.advertise)
            GLib.timeout_add(int(os.environ.get("TEST_AD_DELAY","100")), target.advertise)

        @dbus.service.method("org.bluez.Adapter1")
        def StopDiscovery(self):
            nonlocal discovering
            discovering = False
            events.append("stop")

    class ConnectError(dbus.DBusException):
        _dbus_error_name = "org.bluez.Error.Failed"

    class Peer(dbus.service.Object):
        def __init__(self, address):
            self.address = address
            self.path = ADAPTER + "/dev_" + address.replace(":", "_")
            super().__init__(bus, self.path)
            self.attempts = 0

        @property
        def props(self):
            return {"Address": self.address, "AddressType": "public", "Name": "Meta Band 000Z",
                    "RSSI": dbus.Int16(-62), "Paired": True, "Bonded": True,
                    "Connected": False, "ServicesResolved": False}

        @dbus.service.signal("org.freedesktop.DBus.Properties", signature="sa{sv}as")
        def PropertiesChanged(self, interface, properties, invalidated):
            pass

        def advertise(self):
            packed = bytes.fromhex(self.address.replace(":", ""))[::-1]
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
                sender.sendto(struct.pack("<H6sBB", 0, packed, 1, 1), endpoint)
            self.PropertiesChanged(DEVICE, {"RSSI": dbus.Int16(-62)}, [])
            return False

        @dbus.service.method(DEVICE, async_callbacks=("success", "failure"))
        def Connect(self, success, failure):
            events.append(("connect", self.address, discovering))
            self.attempts += 1
            if self.attempts == 1:
                failure(ConnectError("simulated transient failure"))
                GLib.timeout_add(800, self.advertise)
                return
            self.PropertiesChanged(DEVICE, {"Connected": True}, [])
            success()

            def resolved():
                events.append(("resolved", discovering))
                self.PropertiesChanged(DEVICE, {"ServicesResolved": True}, [])
                return False

            GLib.timeout_add(50, resolved)

    class ObjectManager(dbus.service.Object):
        @dbus.service.method("org.freedesktop.DBus.ObjectManager", out_signature="a{oa{sa{sv}}}")
        def GetManagedObjects(self):
            return {peer.path: {DEVICE: peer.props} for peer in (target, other)}

    target, other = Peer(ADDRESS), Peer(OTHER_ADDRESS)
    controller = Controller(bus, ADAPTER)
    manager = ObjectManager(bus, "/")
    with tempfile.TemporaryDirectory() as directory:
        endpoint = os.path.join(directory, "found")
        child = subprocess.Popen(
            [sys.executable, str(ROOT / "bridge/src/fresh-advertisement.py"), ADAPTER, ADDRESS,
             "Meta Band 000Z", os.environ.get("TEST_SCAN_SECONDS","4"), "connect"],
            env=dict(os.environ, FASTPATH_CONNECTABLE_SOCKET=endpoint), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True)

        def check_exit():
            if child.poll() is None:
                return True
            loop.quit()
            return False

        GLib.timeout_add(25, check_exit)
        loop.run()
        output, error = child.communicate()
        assert child.returncode == 0, error
    reports = [json.loads(line) for line in output.splitlines()]
    if "TEST_AD_DELAY" in os.environ:
        assert reports.pop(0) == {"ready": True}, reports
    assert reports[0] == {"ready": True}, reports
    assert reports[1]["connecting"] and reports[2]["retry"] and reports[3]["connecting"], reports
    assert reports[4]["device"]["address"] == ADDRESS, reports
    assert events == [("filter", "le"), "start", ("connect", ADDRESS, True),
                      ("connect", ADDRESS, True), ("resolved", True), "stop"], events


class BluezScanTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux" and shutil.which("dbus-run-session"), "Linux D-Bus required")
    def test_idle_heartbeat_and_late_connect(self):
        run = subprocess.run(["dbus-run-session", "--", sys.executable, __file__, "--exercise"],
                             env=dict(os.environ, FASTPATH_BLUEZ_STUDIO="1", TEST_AD_DELAY="15800"),
                             text=True, capture_output=True, timeout=25)
        self.assertEqual(run.returncode, 0, run.stderr or run.stdout)

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("dbus-run-session"), "Linux D-Bus required")
    def test_persistent_scan_survives_expiry_before_retry(self):
        run = subprocess.run(["dbus-run-session", "--", sys.executable, __file__, "--exercise"],
                             env=dict(os.environ, FASTPATH_BLUEZ_STUDIO="1", TEST_SCAN_SECONDS="0.35"),
                             text=True, capture_output=True, timeout=12)
        self.assertEqual(run.returncode, 0, run.stderr or run.stdout)

    @unittest.skipUnless(sys.platform == "linux" and shutil.which("dbus-run-session"), "Linux D-Bus required")
    def test_existing_bond_connects_and_retries_during_active_discovery(self):
        run = subprocess.run(["dbus-run-session", "--", sys.executable, __file__, "--exercise"],
                             text=True, capture_output=True, timeout=12)
        self.assertEqual(run.returncode, 0, run.stderr or run.stdout)


if __name__ == "__main__":
    if sys.argv[1:] == ["--exercise"]:
        exercise()
    else:
        unittest.main()
