"""Passively forward Bluetooth connectability to an unprivileged bridge."""
import ctypes
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time


HEADER = struct.Struct("<HHH")
FOUND = struct.Struct("<6sBbIH")
DEVICE_FOUND = 0x0012
NOT_CONNECTABLE = 1 << 2
SCAN_RESPONSE = 1 << 5


def decode_found(packet):
    if len(packet) < HEADER.size + FOUND.size:
        return None
    event, adapter, size = HEADER.unpack_from(packet)
    if event != DEVICE_FOUND or size != len(packet) - HEADER.size:
        return None
    _, address_type, _, flags, eir_size = FOUND.unpack_from(packet, HEADER.size)
    if address_type not in (1, 2) or eir_size != size - FOUND.size or flags & SCAN_RESPONSE:
        return None
    # Forward only controller, peer address/type and connectability. No
    # advertisement contents, other management events, or pairing material.
    address = packet[HEADER.size:HEADER.size + 6]
    connectable = not (flags & NOT_CONNECTABLE)
    return struct.pack("<H6sBB", adapter, address, address_type, int(connectable))


def management_socket():
    sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_RAW, socket.BTPROTO_HCI)
    try:
        sockaddr = struct.pack("=HHH", socket.AF_BLUETOOTH, 0xffff, 3)  # all controllers, HCI_CHANNEL_CONTROL
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.bind(sock.fileno(), sockaddr, len(sockaddr)) < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        sock.settimeout(.12)
        return sock
    except BaseException:
        sock.close()
        raise


def reset_usb_adapter(usb):
    import dbus

    matches = []
    for controller in Path("/sys/class/bluetooth").glob("hci[0-9]*"):
        device = (controller / "device").resolve()
        for node in (device, *device.parents):
            if (node / "idVendor").is_file() and (node / "idProduct").is_file():
                identifier = (node / "idVendor").read_text().strip() + ":" + (node / "idProduct").read_text().strip()
                if identifier.casefold() == usb.casefold():
                    matches.append(controller.name)
                break
    if len(matches) != 1:
        raise RuntimeError("The leased USB Bluetooth adapter could not be identified unambiguously")
    bus = dbus.SystemBus()
    props = dbus.Interface(bus.get_object("org.bluez", f"/org/bluez/{matches[0]}"),
                           "org.freedesktop.DBus.Properties")
    interface = "org.bluez.Adapter1"
    if not props.Get(interface, "Powered", timeout=3):
        raise RuntimeError("The leased adapter is already powered off")
    try:
        props.Set(interface, "Powered", dbus.Boolean(False), timeout=3)
        time.sleep(1)
    finally:
        props.Set(interface, "Powered", dbus.Boolean(True), timeout=4)


def launch(username, *argv):
    import pwd

    user = pwd.getpwnam(username)
    if user.pw_uid == 0:
        raise ValueError("A normal WSL user is required for the FastPath bridge")
    with management_socket() as mgmt:
        os.initgroups(user.pw_name, user.pw_gid)
        os.setgid(user.pw_gid)
        os.setuid(user.pw_uid)
        with (
            tempfile.TemporaryDirectory(prefix="nelloz-ble-", dir="/tmp") as directory,
            socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender,
        ):
            sender.setblocking(False)
            endpoint = os.path.join(directory, "found")
            env = dict(os.environ, HOME=user.pw_dir, USER=user.pw_name, LOGNAME=user.pw_name,
                       FASTPATH_CONNECTABLE_SOCKET=endpoint)
            bridge = subprocess.Popen(argv, env=env, cwd=user.pw_dir)

            def terminate(*_):
                if bridge.poll() is None:
                    bridge.terminate()

            signal.signal(signal.SIGTERM, terminate)
            signal.signal(signal.SIGINT, terminate)
            try:
                while bridge.poll() is None:
                    try:
                        event = decode_found(mgmt.recv(65_541))
                    except TimeoutError:
                        continue
                    if event is not None:
                        try:
                            sender.sendto(event, endpoint)
                        except (FileNotFoundError, ConnectionRefusedError, BlockingIOError):
                            pass
                return bridge.returncode
            finally:
                terminate()
                try:
                    bridge.wait(3)
                except subprocess.TimeoutExpired:
                    bridge.kill()
                    bridge.wait()


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        with management_socket():
            pass
    elif len(sys.argv) == 3 and sys.argv[1] == "--reset-usb":
        reset_usb_adapter(sys.argv[2])
    else:
        raise SystemExit(launch(*sys.argv[1:]))
