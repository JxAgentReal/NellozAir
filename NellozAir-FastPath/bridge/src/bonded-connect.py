"""Use BlueZ service authorization for an existing bond on this D-Bus client."""
import re
import sys


DEVICE = "org.bluez.Device1"
AGENT = "org.bluez.Agent1"
AGENT_PATH = "/local/nelloz/fastpath/bonded"


def permits_service(expected_path, callback_path, properties):
    return expected_path == callback_path and bool(properties.get("Bonded") or properties.get("Paired"))


def connect(path, seconds):
    import dbus
    import dbus.service
    from dbus.mainloop.glib import DBusGMainLoop
    from gi.repository import GLib

    if not re.fullmatch(r"/org/bluez/hci\d+/dev_(?:[0-9A-F]{2}_){5}[0-9A-F]{2}", path):
        raise ValueError("Invalid BlueZ device path")
    DBusGMainLoop(set_as_default=True)
    bus = dbus.SystemBus()
    peer = bus.get_object("org.bluez", path)
    props = dbus.Interface(peer, "org.freedesktop.DBus.Properties")
    manager = dbus.Interface(bus.get_object("org.bluez", "/org/bluez"), "org.bluez.AgentManager1")
    loop = GLib.MainLoop()
    failure = None

    class Rejected(dbus.DBusException):
        _dbus_error_name = "org.bluez.Error.Rejected"

    class BondAgent(dbus.service.Object):
        @dbus.service.method(AGENT, in_signature="os", out_signature="")
        def AuthorizeService(self, device, _uuid):
            if device != path or not permits_service(path, device, props.GetAll(DEVICE, timeout=2)):
                raise Rejected("FastPath authorizes services only for the already bonded band")

        @dbus.service.method(AGENT, in_signature="o", out_signature="")
        def RequestAuthorization(self, _device):
            raise Rejected("FastPath keeps the existing Bluetooth bond")

        @dbus.service.method(AGENT, in_signature="ou", out_signature="")
        def RequestConfirmation(self, _device, _passkey):
            raise Rejected("FastPath keeps the existing Bluetooth bond")

        @dbus.service.method(AGENT, in_signature="", out_signature="")
        def Cancel(self):
            pass

        @dbus.service.method(AGENT, in_signature="", out_signature="")
        def Release(self):
            pass

    def done(error=None):
        nonlocal failure
        failure = error
        loop.quit()

    if not permits_service(path, path, props.GetAll(DEVICE, timeout=2)):
        raise RuntimeError("The band does not have an existing Bluetooth bond")
    agent = BondAgent(bus, AGENT_PATH)
    manager.RegisterAgent(AGENT_PATH, "NoInputNoOutput", timeout=3)
    try:
        if seconds != "check":
            dbus.Interface(peer, DEVICE).Connect(reply_handler=done, error_handler=done, timeout=float(seconds))
            loop.run()
            if failure is not None:
                raise failure
    finally:
        try:
            manager.UnregisterAgent(AGENT_PATH, timeout=2)
        except dbus.DBusException:
            pass
        agent.remove_from_connection()


if __name__ == "__main__":
    try:
        connect(*sys.argv[1:])
    except Exception as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
