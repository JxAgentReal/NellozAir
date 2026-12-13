"""Fast checks of cue ordering, recovery, quality rejection and separate evaluation sessions."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gestures_studio as g
from studio_semg import BandCapture


class GestureStudioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.clock = 1_800_000_000_000
        mock = patch.object(g,"now_ms",side_effect=lambda:self.clock)
        mock.start()
        self.addCleanup(mock.stop)
        self.capture = BandCapture(self.root)
        self.connect("first")

    def connect(self, name):
        self.path = self.root / ("nelloz-capture-"+name+".samples.jsonl")
        self.base = self.clock-1000
        self.seq = 0
        self.append()

    def append(self, gap=False, clipped=False):
        if gap:
            self.seq+=1
        with self.path.open("a",encoding="utf-8") as out:
            while self.base+round(self.seq*7.8125)<=self.clock:
                self.seq+=1
                row=dict(sequence=self.seq,band_timestamp_us=round(self.seq*7812.5),
                         host_received_unix_ms=self.base+round(self.seq*7.8125)-8,
                         samples=[[0 if clipped and n==1 else 32000+(i+n)*2 for n in range(8)] for i in range(16)])
                out.write(json.dumps(row)+"\n")

    def cue(self, draft, i=0, gap=False, clipped=False, prep=2400, settle=350):
        key=draft["plan"][i]
        self.clock+=prep
        self.append()
        cue=self.clock
        self.clock+=(g.NEGATIVE_MS if key==g.REST else g.ACTION_MS)+settle
        self.append(gap,clipped)
        return g.record(self.root,self.capture,dict(role=draft["role"],run=draft["run"],id=key,cue_ms=cue,
                        marks=[] if key==g.REST else [cue+150,cue+450]))

    def test_custom_plan(self):
        def setup(goals,pause=800):
            return g.dispatch("configure",self.root,self.capture,dict(role="custom",goals=goals,pause=pause))
        with self.assertRaises(ValueError):setup({"grip":2},799)
        with self.assertRaises(ValueError):setup({"bad":2})
        self.assertEqual(setup({"grip":2,"point":1})["goal"],3)
        for expected in [{"grip","point"},{"grip"}]:
            run=g.begin(self.root,self.capture,"custom")
            self.assertEqual(set(run["plan"]),expected)
            for i in range(len(expected)):run=self.cue(run,i)
            state=g.finish(self.root,dict(**run,accept=run["saved"],automatic=True))
        self.assertEqual(state["left"],[])
        self.assertEqual(state["completed"],3)
        self.assertEqual(setup({"grip":1})["completed"],0)
        self.assertEqual(g.status(self.root,"train")["counts"]["grip"],0)
        with self.assertRaises(ValueError):g.begin(self.root,self.capture,"check")

    def test_round_journal_and_separate_evaluation(self):
        run=g.begin(self.root,self.capture,"train")
        self.assertEqual(set(run["plan"]),set(g.GESTURES))
        for i in range(13):
            run=self.cue(run,i)
        self.assertEqual(run["saved"],run["plan"])
        self.assertEqual(g.status(self.root,"train")["draft"],run)
        values={**run,"accept":run["saved"][:-1]}
        state=g.finish(self.root,values)
        missing=run["plan"][-1:]
        self.assertEqual(state["left"],missing)
        self.assertEqual(g.finish(self.root,values)["left"],missing)
        doc=g.read(g.folder(self.root,"train")/(run["run"]+".json"))
        self.assertEqual(doc["observed_gaps"],0)
        self.assertEqual(doc["cues"][0]["manual"]["onset_ms"],doc["cues"][0]["cue_ms"]+150)
        raw=g.folder(self.root,"train")/doc["stream"]
        with raw.open() as stream:
            seq=[json.loads(line)["sequence"] for line in stream]
        self.assertEqual(seq,list(range(seq[0],seq[-1]+1)))
        with self.assertRaisesRegex(ValueError,"getrennte"):
            g.begin(self.root,self.capture,"check")
        second=g.begin(self.root,self.capture,"train")
        self.assertEqual(second["plan"],missing)
        self.cue(second)
        state=g.finish(self.root,{**second,"accept":missing})
        self.assertEqual(state["completed"],1)
        self.clock+=5000
        self.connect("second")
        self.path.touch()
        import os
        os.utime(self.path,(1_900_000_000,1_900_000_000))
        check=g.begin(self.root,self.capture,"check")
        self.assertEqual(check["role"],"check")
        self.assertEqual(g.status(self.root,"check")["completed"],0)

    def test_auto_finish_and_next_round(self):
        run=g.begin(self.root,self.capture,"train")
        for i in range(13):
            run=self.cue(run,i)
            if i==0:
                with self.assertRaises(ValueError):
                    g.finish(self.root,{**run,"automatic":True,"accept":run["saved"]})
        result=g.finish(self.root,{**run,"automatic":True,"accept":run["saved"]})
        self.assertEqual(result["completed"],1)
        doc=g.read(g.folder(self.root,"train")/(run["run"]+".json"))
        self.assertEqual(doc["label_source"],"studio_prompt_auto_accepted")
        self.assertEqual(len(g.begin(self.root,self.capture,"train")["plan"]),13)

    def test_fast_round_minimum_gap_and_missed_gesture(self):
        run=g.begin(self.root,self.capture,"train")
        for i in range(13):
            run=self.cue(run,i,prep=1450 if i==0 else 1000,settle=320)
        self.assertEqual(run["saved"],run["plan"])
        skip=run["plan"][3]
        result=g.finish(self.root,{**run,"automatic":True,"accept":[k for k in run["saved"] if k!=skip]})
        self.assertEqual(result["left"],[skip])
        doc=g.read(g.folder(self.root,"train")/(run["run"]+".json"))
        self.assertEqual(doc["observed_gaps"],0)
        self.assertFalse(doc["cues"][3]["confirmed"])
        self.assertTrue(all(c["samples"]==2600*g.BAND_HZ//1000 for c in doc["cues"]))
        retry=g.begin(self.root,self.capture,"train")
        self.assertEqual(retry["plan"],[skip])
        retry=self.cue(retry,prep=1450,settle=320)
        result=g.finish(self.root,{**retry,"automatic":True,"accept":retry["saved"]})
        self.assertEqual(result["completed"],1)

    def test_custom_daily_minutes(self):
        import time
        from threading import Event
        token=Event()
        def wait(seconds):
            self.clock+=round(seconds*1000)
            self.append()
            return False
        for n in (0,-1,121,True,1.25):
            with self.assertRaises(ValueError):
                g.dispatch("custom-daily-start",self.root,self.capture,{"minutes":n})
        with patch.object(g,"Event",return_value=token),patch.object(token,"wait",side_effect=wait):
            result=g.dispatch("custom-daily-start",self.root,self.capture,{"minutes":1})
            self.assertEqual(result["total_ms"],60000)
            while g.daily_status("custom")["running"]:time.sleep(.02)
        report=g.daily_status("custom")
        self.assertIsNone(report["error"])
        self.assertEqual(report["saved"],4)
        self.assertEqual(g.progress(self.root,"custom")["completed"],0)
        self.assertEqual(g.progress(self.root,"custom")["daily_segments"],4)

    def test_daily_resume(self):
        directory=g.folder(self.root,"train")
        directory.mkdir(parents=True)
        g.save(directory/("a"*32+".json"),dict(role="train",state="confirmed",capture_session="first",
               cues=[dict(id=k,confirmed=True) for k in g.GESTURES for _ in range(20)]))
        self.assertEqual(g.progress(self.root,"train")["daily_remaining"],20)
        def wait(seconds):
            self.clock+=round(seconds*1000)
            self.append()
            return False
        import time
        from threading import Event
        for pause in [True,False]:
            token=Event()
            with patch.object(g,"Event",return_value=token),patch.object(token,"wait",side_effect=wait):
                def advance():
                    if pause and g.progress(self.root,"train")["daily_remaining"]==19:
                        token.set()
                g.everyday_block(self.root,self.capture,"train",advance)
                while g.daily_status("train")["running"]:time.sleep(.02)
                self.assertIsNone(g.daily_status("train")["error"])
                self.assertEqual(g.progress(self.root,"train")["daily_remaining"],19 if pause else 0)
        self.assertEqual(len(g.begin(self.root,self.capture,"train")["plan"]),13)

    def test_grip_clipping_channel_and_limit(self):
        samples=[[32000+i]*8 for i in range(1000)]
        for i in range(10):
            samples[i][3]=65535
        self.assertEqual(g.signal_quality(samples)["clipped_fraction_by_channel"][3],.01)
        samples[10][3]=0
        with self.assertRaisesRegex(ValueError,"Kanal 4 übersteuert .*1,10 %"):
            g.signal_quality(samples)

    def test_clipped_and_lost_frames_do_not_count(self):
        run=g.begin(self.root,self.capture,"train")
        self.cue(run,clipped=True)
        self.cue(run,1,gap=True)
        run=self.cue(run,2)
        self.assertEqual(list(run["rejected"]),run["plan"][:2])
        self.assertEqual(run["saved"],run["plan"][2:3])
        with self.assertRaises(ValueError):
            g.finish(self.root,{**run,"accept":run["plan"][:2]})
        s=g.finish(self.root,{**run,"accept":run["saved"]})
        self.assertEqual(sum(s["counts"].values()),1)

    def test_stale_data_and_cross_run_writes(self):
        self.clock+=1100
        with self.assertRaises(ValueError):
            g.begin(self.root,self.capture,"train")
        self.append()
        draft=g.begin(self.root,self.capture,"train")
        with self.assertRaises(ValueError):
            g.begin(self.root,self.capture,"check")
        with self.assertRaises(ValueError):
            g.finish(self.root,dict(role="train",run="../a",accept=[]))
        with self.assertRaises(ValueError):
            g.record(self.root,self.capture,dict(role="train",run=draft["run"],id="everyday",cue_ms=self.clock))
        result=g.finish(self.root,{**draft,"accept":[]})
        self.assertEqual(sum(result["counts"].values()),0)
        self.assertIsNone(result["draft"])

if __name__=="__main__":
    unittest.main()
