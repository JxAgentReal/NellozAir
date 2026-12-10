import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nelloz.autoconnect import advert_connectable, matches_band, wait_for_band


def advertisement(name, rssi, connectable, kind=4):
    packet = SimpleNamespace(is_connectable=connectable, advertisement_type=kind)
    return SimpleNamespace(local_name=name, rssi=rssi,
                           platform_data=(None, SimpleNamespace(adv=packet)))


class AutoconnectTest(unittest.IsolatedAsyncioTestCase):
    def test_exact_device_suffix_and_legacy_connectable(self):
        self.assertTrue(matches_band("Meta Band-7W000Z", "000Z"))
        self.assertTrue(matches_band("Meta Band 000Z", "000Z"))
        self.assertFalse(matches_band("Other equipment 000Z", "000Z"))
        self.assertFalse(matches_band("Meta Band 001Z", "000Z"))
        self.assertTrue(advert_connectable(advertisement("", -44, False, kind=0)))
        self.assertFalse(advert_connectable(advertisement("", -44, False)))
        response_only = SimpleNamespace(platform_data=(None, SimpleNamespace(adv=None)))
        self.assertFalse(advert_connectable(response_only))

    async def test_only_own_connectable_advertisement_above_limit_triggers_handoff(self):
        trace = []
        device = SimpleNamespace(name="Meta Band 000Z")

        class Scanner:
            def __init__(self, detection_callback):
                self.callback = detection_callback

            async def __aenter__(self):
                self.callback(device, advertisement("Meta Band 001Z", -41, True))
                self.callback(device, advertisement("", -71, True))
                reply = SimpleNamespace(local_name="Meta Band 000Z", rssi=-50,
                                        platform_data=(None, SimpleNamespace(adv=None)))
                self.callback(device, reply)
                self.callback(device, advertisement("", -60, False))
                self.callback(device, advertisement("", -56, True))
                self.callback(device, advertisement("", -48, True))

            async def __aexit__(self, *exc):
                trace.append("closed")

        with patch.dict(sys.modules, {"bleak": SimpleNamespace(BleakScanner=Scanner)}):
            dbm = await wait_for_band("000Z", -65, lambda: False, lambda: trace.append("ready"),
                                      lambda rssi: trace.append(("near", rssi)),
                                      lambda rssi: trace.append(("weak", rssi)))
        self.assertEqual(dbm, -56)
        self.assertEqual(trace, [("weak", -71), ("near", -50), "ready", "closed"])
