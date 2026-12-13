"""Keep a single BlueZ connection. Record only for a live local studio request."""
from contextlib import ExitStack
from pathlib import Path
import json
import time
from uuid import uuid4


class MotionWatch:
    """Resubscribe once before abandoning a stalled connection."""
    def __init__(self):
        self.sent_at = None
        self.last_attempt = -1.e10

    def check(self, now, last, send):
        if last is None or now-last < 1.5:
            self.sent_at = None
            return False
        if self.sent_at is None and now-self.last_attempt >= 8:
            send("restart-motion")
            self.sent_at = self.last_attempt = now
            print("Ausrichtung fehlt. Bewegungskanal wird auf derselben Verbindung erneuert.",flush=True)
        return now-last >= 8 and (self.sent_at is None or now-self.sent_at >= 3)


class SharedStudio:
    def __init__(self, path):
        self.root=Path(path)
        self.root.mkdir(parents=True,exist_ok=True)
        self.session="nelloz-capture-"+uuid4().hex
        self.stack=ExitStack()
        self.files={}
        self.next_check=0
        self.active=False
        self.failed=False

    def requested(self, now):
        if now<self.next_check:
            return self.active
        self.next_check=now+.2
        for request in self.root.glob(".share-*"):
            try:
                # The writer can renew during glob/stat. Read the clock last.
                # Allow small differences between NTFS and the process clock.
                renewed=request.stat().st_mtime_ns
                age=time.time_ns()-renewed
                if -100_000_000 <= age < 4_000_000_000:
                    return True
            except FileNotFoundError:
                continue
        return False

    def switch(self, active):
        self.active=active
        self.failed=False
        if not active:
            self.stack.close()
            self.files.clear()

    def feed(self, stamp, event):
        if not self.active or self.failed:
            return
        # Windows adjusts wall time independently of the monotonic receive
        # clock. Preserve queue delay without accumulating session drift.
        delay_ns=max(0,time.monotonic_ns()-round(stamp*1e9))
        ms=(time.time_ns()-delay_ns)//1_000_000
        k=event["type"]
        if k=="emg":
            a=event["values"]
            if len(a)!=128:return
            ext="samples"
            row=dict(host_received_unix_ms=ms,sequence=event["sequence"],band_timestamp_us=event["at"],
                     samples=[a[i:i+8] for i in range(0,128,8)])
        elif k in ("hand","orientation","gyro","gesture"):
            ext="events"
            row=dict(host_received_unix_ms=ms,event=event)
        elif k=="scores":
            ext="scores"
            row=dict(ms=ms,scores=event["scores"])
        else:
            return
        try:
            if ext not in self.files:
                path=self.root/(self.session+"."+ext+".jsonl")
                self.files[ext]=self.stack.enter_context(path.open("a",encoding="utf-8",buffering=1))
            self.files[ext].write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
        except (ValueError,OSError) as exc:
            self.failed=True
            print(f"Studio-Schreibfehler, Windows-Eingabe bleibt pausiert: {exc}",flush=True)
