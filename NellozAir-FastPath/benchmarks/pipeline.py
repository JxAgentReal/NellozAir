"""Replay encrypted fixture traffic from WSL into the real Windows reader and queue."""
import argparse
import math
from pathlib import Path
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nelloz.band import Band, command
from nelloz.controls import Contacts, Pointer
from nelloz.fastpath import Trace


class Sink:
    def move(self, dx, dy):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--distro", default="NeuralBandLab")
    parser.add_argument("--user", default="bandlab")
    args = parser.parse_args()
    trace = Trace(args.out)
    sink = Sink()
    contacts = Contacts(sink, Pointer(sink))
    with Band(args.distro, args.user, trace=trace) as band:
        _, bun = command(band.wsl("sh", "-lc",
                                  'command -v bun || ls /opt/neuralband-bun/bun-linux-x64/bun'))
        band.bridge = subprocess.Popen(band.wsl(bun, band.linux_path(ROOT / "benchmarks/pipeline.ts")),
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       encoding="utf-8", bufsize=1)
        reader = threading.Thread(target=band.read_events, daemon=True)
        reader.start()
        deadline = time.monotonic() + 20
        received = 0
        for _ in range(10):
            trace.request_clock(band.send)
            time.sleep(.025)
        band.send("replay")
        try:
            while time.monotonic() < deadline:
                try:
                    item = band.receive(.06)
                except EOFError:
                    break
                if item is None:
                    continue
                stamp, event = item
                if event["type"] != "orientation":
                    continue
                phase = (received + 1) / 100
                expected = (math.cos(phase), math.sin(phase), 0., 0.)
                if (event["at"] != (received + 1) * 2500 or len(event["values"]) != 4 or
                        any(abs(a - b) > 1e-6 for a, b in zip(event["values"], expected))):
                    raise RuntimeError(f"Fixture content or order changed at event {received + 1}")
                trace.start_event(event)
                try:
                    contacts.motion(event, stamp)
                    received += 1
                finally:
                    trace.end_event()
                if received % 100 == 0:
                    trace.request_clock(band.send)
        finally:
            band.send("stop")
        if band.bridge.wait(5) or received != 1200 or len(trace.rows) != 1200:
            raise RuntimeError(f"Fixture incomplete ({received}/1200)")
        reader.join(1)
    diagnosis = trace.report()
    timing = diagnosis["stages"]
    if (not diagnosis["clock"]["probes"] or diagnosis["clock"]["pipe_samples_outside_bound"] or
            timing["l2cap_worker_to_bridge"]["median"] < 0):
        raise RuntimeError("The bridge and worker could not be timestamped on a shared monotonic axis")
    trace.save()
    print(f"1200 encrypted fixtures processed. Simulated transport report: {args.out}")


if __name__ == "__main__":
    main()
