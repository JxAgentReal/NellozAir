#!/bin/sh
set -eu
if [ "${1:-}" ]; then
    install -d /mnt/wsl/neuralband-firmware/intel
    for file in "$1"/ibt-0093-0291.ddc "$1"/ibt-0093-0291.sfi; do
        install -m 0644 "$file" /mnt/wsl/neuralband-firmware/intel/
    done
    if [ -w /sys/module/firmware_class/parameters/path ]; then
        printf '%s' /mnt/wsl/neuralband-firmware > /sys/module/firmware_class/parameters/path
    fi
fi
modprobe cmac
modprobe btusb
if ! busctl --system --timeout=2s list >/dev/null 2>&1; then
    install -d /run/dbus
    dbus-uuidgen --ensure
    dbus-daemon --system --fork </dev/null >/dev/null 2>&1
fi
if ! pgrep -x bluetoothd >/dev/null; then
    bluetoothd=$(command -v bluetoothd || true)
    if [ -z "$bluetoothd" ]; then
        for path in /usr/libexec/bluetooth/bluetoothd /usr/lib/bluetooth/bluetoothd; do
            if [ -x "$path" ]; then bluetoothd=$path; break; fi
        done
    fi
    [ -n "$bluetoothd" ] || { echo "BlueZ ist in WSL nicht installiert." >&2; exit 1; }
    nohup "$bluetoothd" </dev/null >/dev/null 2>&1 &
    sleep 1
    pgrep -x bluetoothd >/dev/null
fi
