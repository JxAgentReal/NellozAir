import argparse, csv, importlib.util, json, random, time
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("capture002",HERE.with_name("Nelloz-Orchestrator-002")/"band_capture.py")
helper=importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("plan","cue","record"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--session",choices=("calibration","evaluation"),required=True)
    p.add_argument("--block",type=int,choices=(1,2),default=1)
    a=p.parse_args()
    root=a.out/a.session
    root.mkdir(exist_ok=True,parents=True)
    seed=2027 if a.session=="calibration" else 2028
    if a.command=="plan":
        helper.plan(root,seed,20)
        (root/"session-protocol.json").write_text(json.dumps({"role":a.session,"negatives_seconds":300,
          "sync":"Film the hand and record audio. Keep the audible sync marks at start and end. Cues are not event annotations.",
          "review":"Mark actual gesture onset and offset from video; timestamp audible snap or visible contact independently."},indent=2))
    elif a.command=="record":
        import sys
        helper.record(root,sys.stdin)
    else:
        import winsound
        with (root/"cue-plan.csv").open(newline="",encoding="utf-8") as f:
            prompts=list(csv.DictReader(f))
        prompts=prompts[(a.block-1)*130:a.block*130]
        with (root/f"cue-clock-{a.block}.jsonl").open("x",encoding="utf-8",buffering=1) as log:
            def stamp(kind,**x):
                log.write(json.dumps({"kind":kind,"unix_ns":time.time_ns(),"monotonic_ns":time.monotonic_ns(),**x})+"\n")
            input("Start the band recorder and camera, then press Enter. ")
            stamp("sync_start")
            winsound.Beep(1200,180)
            for row in prompts:
                print(row["gesture_prompt"],flush=True)
                time.sleep(float(row["pre_cue_jitter_seconds"]))
                stamp("cue",**row)
                winsound.Beep(740,65)
                time.sleep(1.05)
            print("Two and a half minutes of ordinary activity. Use the keyboard, mouse, and nearby objects.",flush=True)
            stamp("negative_start")
            time.sleep(150)
            stamp("negative_end")
            stamp("sync_end")
            winsound.Beep(1200,180)

if __name__=="__main__":
    main()
