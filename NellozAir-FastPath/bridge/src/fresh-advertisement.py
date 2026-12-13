"""Discover the enrolled band from live BlueZ signals without modifying its bond."""
import json
import os
import re
import signal
import socket
import struct
import sys
import time


DEVICE = "org.bluez.Device1"
ADVERTISEMENT = {"RSSI", "ManufacturerData", "ServiceData", "AdvertisingData"}
RADIO_EVENT = struct.Struct("<H6sBB")


class ConnectableReports:
    def __init__(self, adapter):
        self.adapter = int(adapter.rsplit("hci", 1)[1])
        self.latest = {}

    def observe(self, packet, now):
        if len(packet) != RADIO_EVENT.size:
            return None
        adapter, raw, address_type, connectable = RADIO_EVENT.unpack(packet)
        if adapter != self.adapter or address_type not in (1, 2):
            return None
        address = raw[::-1].hex(":").upper()
        self.latest[address] = (connectable == 1, now)
        return address

    def ready(self, addresses, now):
        return any(address in self.latest and self.latest[address][0] and
                   0 <= now - self.latest[address][1] <= 1.5 for address in addresses)


class Advertisements:
    def __init__(self, adapter, address, name, require_bond=False, radio=None):
        self.prefix = adapter + "/dev_"
        self.address = address.upper()
        self.suffix = name.strip()[-4:].upper()
        self.require_bond = require_bond
        self.radio = radio
        self.devices = {}

    def update(self, path, changed, *, live=False, invalidated=()):
        if not path.startswith(self.prefix) or "/" in path[len(self.prefix):]:
            return None
        props = self.devices.setdefault(path, {})
        props.update(changed)
        for key in invalidated:
            props.pop(key, None)
        if not live or (self.radio is None and not ADVERTISEMENT.intersection(changed)):
            return None
        address = str(props.get("Address", "")).upper()
        name = str(props.get("Name") or props.get("Alias") or "").strip()
        matched_name = (len(self.suffix) == 4 and re.fullmatch(r"Meta\s+Band[\s-]+[A-Z0-9]+", name, re.I)
                        and name.upper().endswith(self.suffix))
        if not re.fullmatch(r"(?:[0-9A-F]{2}:){5}[0-9A-F]{2}", address):
            return None
        if address != self.address and not matched_name:
            return None
        if self.require_bond and not (props.get("Paired") or props.get("Bonded")):
            return None
        if self.radio is not None:
            path_address = path[len(self.prefix):].replace("_", ":").upper()
            if not self.radio.ready((address, path_address), time.monotonic()):
                return None
        device = {"address": address, "addressType": "random" if props.get("AddressType") == "random" else "public",
                  "name": name}
        if "RSSI" in props:
            device["rssi"] = int(props["RSSI"])
        return {"path": path, "device": device}


def scan(adapter, address, name, seconds, pairing):
    import dbus
    from dbus.mainloop.glib import DBusGMainLoop
    from gi.repository import GLib

    DBusGMainLoop(set_as_default=True)
    bus = dbus.SystemBus()
    manager = dbus.Interface(bus.get_object("org.bluez", "/"), "org.freedesktop.DBus.ObjectManager")
    discovery = dbus.Interface(bus.get_object("org.bluez", adapter), "org.bluez.Adapter1")
    loop = GLib.MainLoop()
    connect_while_scanning = pairing == "connect"
    endpoint = os.environ.get("FASTPATH_CONNECTABLE_SOCKET")
    radio = ConnectableReports(adapter) if endpoint else None
    tracker = Advertisements(adapter, address, name, require_bond=pairing != "pair", radio=radio)
    result = None
    pending = None
    retry_at = 0

    def finish_connection():
        nonlocal pending, result
        if pending is None:
            return False
        properties = tracker.devices.get(pending["path"], {})
        if properties.get("Connected") and properties.get("ServicesResolved"):
            result = pending
            pending = None
            loop.quit()
            return True
        return False

    def connect(candidate):
        nonlocal pending
        pending = candidate
        print('{"connecting":true}', flush=True)
        device = dbus.Interface(bus.get_object("org.bluez", candidate["path"]), DEVICE)

        def connection_failed(error=None):
            nonlocal pending, retry_at
            if pending is not candidate or finish_connection():
                return False
            name = error.get_dbus_name() if error else "gatt-timeout"
            if name == "org.freedesktop.DBus.Error.NoReply" and tracker.devices.get(candidate["path"], {}).get("Connected"):
                # The ACL is already up. Allow service discovery until the GATT watchdog.
                return False
            if name in ("gatt-timeout", "org.freedesktop.DBus.Error.NoReply"):
                device.Disconnect(reply_handler=lambda: None, error_handler=lambda _: None, timeout=3)
            pending = None
            retry_at = time.monotonic() + 0.6
            print(json.dumps({"retry": name}), flush=True)
            return False

        # Keep this discovery session running while the kernel establishes
        # the link. Stopping discovery first can enable a controller-side
        # filter that misses the bonded band's resolvable private address.
        device.Connect(reply_handler=finish_connection, error_handler=connection_failed, timeout=14)
        GLib.timeout_add(16_000, connection_failed)

    def observe(path, props, invalidated=()):
        nonlocal result
        if result is not None:
            return
        path = str(path)
        candidate = tracker.update(path, props, live=True, invalidated=invalidated)
        if pending is not None:
            if pending["path"] == path and ("Connected" in props or "ServicesResolved" in props):
                finish_connection()
            return
        if candidate is None:
            return
        if connect_while_scanning:
            if candidate["device"]["address"] == tracker.address and time.monotonic() >= retry_at:
                connect(candidate)
        else:
            result = candidate
            loop.quit()

    def added(path, interfaces):
        if DEVICE in interfaces:
            observe(path, interfaces[DEVICE])

    def changed(interface, props, invalidated, path=None):
        if interface == DEVICE and path is not None:
            observe(path, props, invalidated)

    def removed(path, interfaces):
        if DEVICE in interfaces:
            tracker.devices.pop(str(path), None)

    for path, interfaces in manager.GetManagedObjects().items():
        if DEVICE in interfaces:
            tracker.update(str(path), interfaces[DEVICE])
    bus.add_signal_receiver(added, "InterfacesAdded", "org.freedesktop.DBus.ObjectManager", "org.bluez")
    bus.add_signal_receiver(removed, "InterfacesRemoved", "org.freedesktop.DBus.ObjectManager", "org.bluez")
    bus.add_signal_receiver(changed, "PropertiesChanged", "org.freedesktop.DBus.Properties", "org.bluez",
                            path_keyword="path")

    def stop():
        loop.quit()
        return False

    def scan_expired():
        # A late advertisement must get its full, bounded GATT window.
        if pending is not None:
            return True
        return stop()

    if connect_while_scanning and os.environ.get("FASTPATH_BLUEZ_STUDIO") == "1":
        adapter_props = dbus.Interface(bus.get_object("org.bluez", adapter), "org.freedesktop.DBus.Properties")

        def heartbeat():
            if pending is None:
                try:
                    if not adapter_props.Get("org.bluez.Adapter1", "Discovering", timeout=2):
                        return stop()
                except dbus.DBusException:
                    return stop()
                print('{"ready":true}', flush=True)
            return True

        GLib.timeout_add(15000, heartbeat)
    else:
        GLib.timeout_add(max(1, round(float(seconds) * 1000)), scan_expired)
    GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, stop)
    receiver = None
    if endpoint:
        receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        receiver.setblocking(False)
        receiver.bind(endpoint)

        def found(_, condition):
            if condition & (GLib.IO_ERR | GLib.IO_HUP):
                return False
            while True:
                try:
                    packet = receiver.recv(64)
                except BlockingIOError:
                    return True
                observed = radio.observe(packet, time.monotonic())
                if observed:
                    path = tracker.prefix + observed.replace(":", "_")
                    for candidate, props in tracker.devices.items():
                        if candidate == path or props.get("Address") == observed:
                            observe(candidate, {})

        GLib.io_add_watch(receiver.fileno(), GLib.PRIORITY_DEFAULT, GLib.IO_IN | GLib.IO_ERR | GLib.IO_HUP, found)

    discovery.SetDiscoveryFilter({"Transport": "le", "DuplicateData": dbus.Boolean(True)})
    try:
        discovery.StartDiscovery()
        try:
            print('{"ready":true}', flush=True)
            loop.run()
        finally:
            try:
                discovery.StopDiscovery(timeout=2)
            except dbus.DBusException:
                pass
    finally:
        if receiver:
            receiver.close()
            os.unlink(endpoint)
    if result is not None:
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    scan(*sys.argv[1:])
