import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import os

from nelloz.shared_studio import MotionWatch, SharedStudio


class SharedTests(unittest.TestCase):
    def test_receive_time_tracks_wall_clock_with_queue_delay(self):
        with tempfile.TemporaryDirectory() as tmp:
            shared=SharedStudio(tmp)
            shared.switch(True)
            with patch.object(time,'monotonic_ns',return_value=10_050_000_000), patch.object(time,'time_ns',return_value=100_000_000_000):
                shared.feed(10.,dict(type='emg',at=100,sequence=1,values=[0]*128))
            shared.switch(False)
            row=json.loads(next(Path(tmp).glob('*.samples.jsonl')).read_text())
            self.assertEqual(row['host_received_unix_ms'],99950)

    def test_renewal_during_directory_scan_never_switches_to_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shared=SharedStudio(root)
            shared.switch(True)
            marker=root/'.share-client'
            marker.touch()
            clock=[time.time_ns()]
            def renew(*args):
                clock[0]+=2_000_000
                os.utime(marker,ns=(clock[0],clock[0]))
                return [marker]
            with patch.object(Path,'glob',side_effect=renew), patch.object(time,'time_ns',side_effect=lambda:clock[0]), patch.object(time,'time',side_effect=lambda:clock[0]/1e9):
                for i in range(100):
                    self.assertTrue(shared.requested(i))
            marker.unlink()
            self.assertFalse(shared.requested(101))

    def test_motion_stall_can_recover_without_reconnection(self):
        watchdog=MotionWatch()
        sent=[]
        self.assertFalse(watchdog.check(10,None,sent.append))
        self.assertFalse(watchdog.check(11,10,sent.append))
        self.assertFalse(watchdog.check(12,10,sent.append))
        self.assertFalse(watchdog.check(14.5,10,sent.append))
        self.assertFalse(watchdog.check(14.6,14.55,sent.append))
        self.assertEqual(sent,["restart-motion"])
        self.assertFalse(watchdog.check(24,22,sent.append))
        self.assertTrue(watchdog.check(30,22,sent.append))
        self.assertEqual(len(sent),2)

    def test_stale_studio_lease_expires(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shared=SharedStudio(root)
            now=time.monotonic()
            self.assertFalse(shared.requested(now))
            marker=root/'.share-client'
            marker.touch()
            self.assertTrue(shared.requested(now+1))
            shared.switch(True)
            past=time.time()-6
            os.utime(marker,(past,past))
            self.assertFalse(shared.requested(now+2))
            shared.switch(False)

    def test_shared_stream_matches_studio_and_never_writes_while_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shared=SharedStudio(root)
            e=dict(type='emg',at=1000000,sequence=100,values=list(range(128)))
            shared.feed(time.monotonic(),e)
            self.assertEqual(list(root.iterdir()),[])
            for i in range(2):
                shared.switch(True)
                shared.feed(time.monotonic(),dict(e,sequence=100+i))
                shared.feed(time.monotonic(),dict(type='orientation',at=11,values=[1,0,0,0]))
                shared.feed(time.monotonic(),dict(type='scores',scores=[.2,.3]))
                shared.switch(False)
                shared.feed(time.monotonic(),e)
            self.assertEqual(len(list(root.iterdir())),3)
            rows=[json.loads(line) for line in next(root.glob('*.samples.jsonl')).read_text().splitlines()]
            self.assertEqual([r['sequence'] for r in rows],[100,101])
            self.assertEqual(rows[1]['samples'][-1],list(range(120,128)))
            self.assertEqual(rows[0]['band_timestamp_us'],1000000)

    def test_studio_release_does_not_stop_background(self):
        import capture_windows as cw
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/('.studio-'+'a'*32)
            path.touch()
            args=SimpleNamespace(studio_dir=root,studio_presence=path)
            def release(_):
                self.assertEqual(len(list(root.glob('.share-*'))),1)
                path.unlink()
            with patch.object(cw,'task_state',return_value='Running'),patch.object(cw,'task_command') as tc,patch.object(cw.time,'sleep',side_effect=release):
                cw.request_shared_stream(args)
                tc.assert_not_called()
            self.assertEqual(list(root.iterdir()),[])
