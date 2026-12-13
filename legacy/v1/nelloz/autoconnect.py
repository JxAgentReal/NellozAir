"""Discover an enrolled Meta band in range before handing Bluetooth to WSL."""

import asyncio
import re


def matches_band(name, suffix):
    if not re.fullmatch(r"[A-Z0-9]{4}", suffix, re.IGNORECASE):
        return False
    match = re.fullmatch(r"Meta\s+Band[\s-]+([A-Z0-9]+)", name.strip(), re.IGNORECASE)
    return bool(match and match[1].upper().endswith(suffix.upper()))


def advert_connectable(advertisement):
    if len(advertisement.platform_data) >= 2:
        raw = advertisement.platform_data[1]
        if hasattr(raw, "adv"):
            packet = raw.adv
            if packet is None:
                # WinRT may report a scan response before it sees the advertised packet.
                return False
            kind = getattr(packet, "advertisement_type", None)
            # Legacy connectable undirected/directed advertisements have types 0 and 1.
            if kind in (0, 1):
                return True
            return bool(getattr(packet, "is_connectable", False))
    return True


async def wait_for_band(suffix, minimum_rssi, stop_requested, on_ready, on_presence, on_weak=None):
    from bleak import BleakScanner

    ready = asyncio.Event()
    accepted = None
    seen = False
    weak = False

    def received(device, advertisement):
        nonlocal accepted, seen, weak
        if accepted is not None:
            return
        # Windows can supply the name in the scan response only.
        name = advertisement.local_name or device.name or ""
        if not matches_band(name, suffix):
            return
        if advertisement.rssi < minimum_rssi:
            if not weak and on_weak:
                weak = True
                on_weak(advertisement.rssi)
            return
        if not seen:
            seen = True
            on_presence(advertisement.rssi)
        if advert_connectable(advertisement):
            accepted = advertisement.rssi
            ready.set()

    loop = asyncio.get_running_loop()
    announced = False
    while not stop_requested():
        # Replace a silently stopped Windows watcher after a radio reset or sleep.
        async with BleakScanner(detection_callback=received):
            if not announced:
                on_ready()
                announced = True
            deadline = loop.time() + 120
            while not stop_requested() and loop.time() < deadline:
                try:
                    await asyncio.wait_for(ready.wait(), timeout=.5)
                    return accepted
                except TimeoutError:
                    pass
    return None


def scan(suffix, minimum_rssi, stop_requested, on_ready, on_presence, on_weak=None):
    # Keep COM/BLE on the scanner thread. UI Automation may use STA on the
    # desktop thread once the band has connected.
    return asyncio.run(wait_for_band(suffix, minimum_rssi, stop_requested, on_ready, on_presence, on_weak))
