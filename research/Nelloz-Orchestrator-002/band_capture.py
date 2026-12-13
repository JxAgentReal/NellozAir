"""Passively record a user-supplied Nelloz bridge stream to a research folder."""
import argparse
import csv
import datetime
import json
from pathlib import Path
import random
import sys
import time


GESTURES=("point","peace","grip","spread","one","two","three","little-tap","ring-tap",
          "middle-snap","wiggle","curl-flow","extend-flow")


def decode(row):
    if "event" in row:
        row=row["event"]
    if "samples" in row and "band_timestamp_us" in row:
        data=row["samples"]
        row={"type":"emg","at":row["band_timestamp_us"],"sequence":row["sequence"],
             "values":[sample for values in data for sample in values]}
    if row.get("type")!="emg":
        return None
    seq,at,values=row["sequence"],row["at"],row["values"]
    if type(seq) is not int or type(at) is not int or len(values)!=128:
        raise ValueError("Invalid EMG framing")
    if seq<0 or at<0 or any(type(v) is not int or not 0<=v<=65535 for v in values):
        raise ValueError("Invalid ADC counts")
    return {"sequence":seq,"band_timestamp_us":at,"samples":[values[i:i+8] for i in range(0,128,8)]}


def record(folder,source):
    path=folder/"band.samples.jsonl"
    count=0
    rejected=0
    previous=None
    with path.open("x",encoding="utf-8",buffering=1) as output:
        for line in source:
            wall=time.time_ns()
            mono=time.monotonic_ns()
            try:
                row=decode(json.loads(line))
            except (ValueError,TypeError,KeyError):
                rejected+=1
                continue
            if row is None:
                continue
            seq,ts=row["sequence"],row["band_timestamp_us"]
            state="first"
            if previous is not None:
                if seq<=previous[0] or ts<=previous[1]:
                    state="reset_or_reordered"
                elif seq>previous[0]+1:
                    state="gap"
                else:
                    state="contiguous"
            previous=(seq,ts)
            row.update(host_received_unix_ns=wall,host_received_monotonic_ns=mono,continuity=state)
            output.write(json.dumps(row,separators=(",",":"))+"\n")
            count+=1
    (folder/"stream-report.json").write_text(json.dumps({"packets":count,"rejected_lines":rejected},indent=2),encoding="utf-8")
    if not count:
        raise SystemExit("No usable EMG rows.")


def plan(folder,seed,repeats):
    rng=random.Random(seed)
    order=list(GESTURES)*repeats
    rng.shuffle(order)
    schedule=[(i+1,g,round(rng.uniform(1.0,2.4),3)) for i,g in enumerate(order)]
    with (folder/"cue-plan.csv").open("x",encoding="utf-8",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(("trial","gesture_prompt","pre_cue_jitter_seconds"))
        w.writerows(schedule)
    with (folder/"reviewer-annotations.csv").open("x",encoding="utf-8",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(("reviewer_id","clip_id","gesture","source","onset_video_pts_ms","offset_video_pts_ms",
                    "contact_video_pts_ms","snap_audio_pts_ms","confidence","ambiguous","clock_sync_error_ms"))
    (folder/"session.json").write_text(json.dumps({"created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "seed":seed,"repeats_per_class":repeats,"gesture_count":len(order),
         "cue_labels_are_truth":False},indent=2),encoding="utf-8")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("record","plan","self-test"))
    p.add_argument("--out",type=Path)
    p.add_argument("--seed",type=int,default=2027)
    p.add_argument("--repeats",type=int,default=10)
    args=p.parse_args()
    if args.command=="self-test":
        from tempfile import TemporaryDirectory
        row=decode({"type":"emg","sequence":1,"at":488,"values":list(range(128))})
        assert row["samples"][-1][-1]==127
        assert decode(row)==row
        assert decode({"type":"connected"}) is None
        assert len(GESTURES)==13
        with TemporaryDirectory() as temp:
            target=Path(temp)
            plan(target,2027,2)
            with (target/"cue-plan.csv").open(newline="",encoding="utf-8") as f:
                assert len(list(csv.DictReader(f)))==26
            test=[json.dumps(row),json.dumps(dict(row,sequence=3,band_timestamp_us=16500)),"bad"]
            record(target,test)
            with (target/"band.samples.jsonl").open(encoding="utf-8") as f:
                assert [json.loads(k)["continuity"] for k in f]==["first","gap"]
            assert json.loads((target/"stream-report.json").read_text())=={"packets":2,"rejected_lines":1}
        print(json.dumps({"passed":7,"scope":"Local fixture only. No Bluetooth or physical recordings used."}))
        return
    if args.out is None:
        p.error("--out is required")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.command=="record":
        record(args.out,sys.stdin)
    else:
        plan(args.out,args.seed,args.repeats)


if __name__=="__main__":
    main()
