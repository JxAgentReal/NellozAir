from collections import Counter, defaultdict
import csv
import html
from pathlib import Path
import sys

import numpy as np

from extract import OUT, BASE, TEACHER, OLD, manifest, read_bdf, save, sha
from pilot import POSES, HOLD_FRAMES, intervals
from emg2pose_data import targets
from train_hand_pose import pose_candidates, restrict_stages

FIELDS=(("label",16),("transducer",80),("unit",8),("pmin",8),("pmax",8),
        ("dmin",8),("dmax",8),("prefilter",80),("samples_per_record",8),("reserved",32))


def header(path):
    with path.open("rb") as f:
        lead=f.read(256)
        n=int(lead[252:256])
        values={}
        for field,width in FIELDS:
            data=f.read(width*n)
            values[field]=[data[i:i+width].decode("ascii").strip() for i in range(0,len(data),width)]
    ordered=[f"emg{i}" for i in range(16)]+[f"joint{i}" for i in range(20)]
    labels=values.pop("label")
    assert [s for s in labels if s in ordered]==ordered
    fields={label:{key:vals[labels.index(label)] for key,vals in values.items()} for label in ordered}
    return {"record":path.stem,"seconds_per_record":float(lead[244:252]),"fields":fields,
            "annotation_channel_count":len(labels)-len(ordered)}


def label_probe():
    stages=defaultdict(Counter)
    audit=defaultdict(Counter)
    candidates=[]
    arrays={}
    validated=False
    for r,(fold,path,stage,subject) in enumerate(manifest()):
        file=Path(path)
        with np.load(path) as old:
            y=old["truth"].astype(bool)
            at=old["frame"]
        emg,joints=read_bdf(BASE/".fastpath/emg2pose-bdf"/(file.stem+".bdf"))
        start=at[:,None]-np.arange(6,-1,-1)[None,:]*128
        x=np.median(np.nan_to_num(joints[start[:,:,None]+np.arange(128)]),axis=2)
        raw=np.stack([pose_candidates(targets(clip))[-1] for clip in x])
        gate=restrict_stages(raw.copy(),stage)
        for i,k in enumerate(POSES):
            audit[k]["ungated_positive_frames"]+=int(raw[:,i].sum())
            audit[k]["stage_suppressed_frames"]+=int((raw[:,i]&~gate[:,i]).sum())
            audit[k]["reconstruction_mismatch_frames"]+=int((gate[:,i]!=y[:,i]).sum())
            n=int(y[:,i].sum())
            if n:
                stages[k][stage]+=n
            if fold!="validation" or sum(row["gesture"]==k for row in candidates)>=3:
                continue
            eligible=intervals(y[:,i],at//128,HOLD_FRAMES[i])
            if not len(eligible):
                continue
            for lo,hi in eligible[:1]:
                row=int(np.searchsorted(at//128,lo))
                anchor=int(at[row]+128)
                begin=max(0,anchor-768)
                end=min(len(emg),anchor+768)
                small=targets(joints[begin:end])
                derivative=np.gradient(small[:,:4],axis=0)*2000
                pick=int(np.argmax(np.linalg.norm(derivative,axis=1)))
                if 7<=i<=9:
                    finger=(3,2,1)[i-7]
                    pick=int((np.argmax if i!=9 else np.argmin)(derivative[:,finger]))
                key=f"candidate_{len(candidates):02d}"
                arrays[key+"_emg"]=emg[begin:end]
                arrays[key+"_joints"]=joints[begin:end]
                candidates.append({"id":key,"record_id":r,"gesture":k,"stage":stage,"subject":subject,
                                   "sample_rate_hz":2000,"clip_start_sample":begin,"proxy_bin_end_sample":anchor,
                                   "motion_candidate_sample":begin+pick,"status":"requires_independent_review",
                                   "motion_candidate_basis":"Largest signed finger speed for taps/snap, joint speed magnitude for all other classes. Source pose was captured at 60 Hz and upsampled."})
    np.savez_compressed(OUT/"candidate-motion-trajectories.npz",**arrays)
    save("candidate-motion-manifest.json",candidates)
    save("label-quality.json",{"per_class_gate_audit":audit,"dataset_stage_by_positive_count":stages,
            "macro_timing_basis":"128 samples median, 256 sample comparison for dynamic gestures, then optional stage gate and hold interval.",
            "stage_used_by_inference":False,"independent_physical_labels":0,"candidate_count":len(candidates),
            "raw_pose_hz":60,"aligned_sample_hz":2000,
            "source":"https://arxiv.org/html/2412.02725v1#A2.SS3"})
    visualize(candidates,arrays)


def visualize(candidates,arrays):
    def chart(data,colors,marker,anchor):
        length=len(data)
        t=np.arange(0,length,8)
        coord=lambda t: 10+t/length*780
        width=800
        base=['<svg viewBox="0 0 800 125" role="img">']
        for i,color in enumerate(colors):
            span=max(float(np.nanmax(data[:,i])-np.nanmin(data[:,i])),1e-6)
            y=110-98*(data[t,i]-np.nanmin(data[:,i]))/span
            pts=" ".join(f"{coord(j):.1f},{v:.1f}" for j,v in zip(t,y))
            base.append(f'<polyline points="{pts}" stroke="{color}" fill="none" stroke-width="1.5"/>')
        for j,c in ((marker,"#dc2626"),(anchor,"#334155")):
            x=coord(j)
            base.append(f'<line x1="{x:.2f}" x2="{x:.2f}" y1="0" y2="125" stroke="{c}" stroke-dasharray="4,3"/>')
        return "".join(base)+"</svg>"
    cards=[]
    for r in candidates:
        a=r["id"]
        signal=arrays[a+"_emg"]
        rms=np.sqrt(np.convolve((signal**2).mean(axis=1),np.ones(32)/32,mode="same"))[:,None]
        joints=targets(arrays[a+"_joints"])[:,:4]
        m=r["motion_candidate_sample"]-r["clip_start_sample"]
        b=r["proxy_bin_end_sample"]-r["clip_start_sample"]
        label=html.escape(f"{r['gesture']} · {r['stage']} · {a}")
        cards.append(f"<details><summary>{label}</summary><p>Finger curl</p>"+
                     chart(joints,("#2563eb","#16a34a","#d97706","#9333ea"),m,b)+
                     "<p>EMG RMS across channels</p>"+chart(rms,("#0891b2",),m,b)+"</details>")
    page='''<!doctype html><meta charset="utf-8"><title>Nelloz candidate event review</title>
<style>body{margin:2rem auto;max-width:900px;padding:0 1rem;font:16px system-ui;color:#17233b;background:#f8fafc}details{margin:.5rem 0;padding:.6rem 1rem;background:white;border:1px solid #cbd5e1;border-radius:8px}summary{cursor:pointer}svg{width:100%;background:#f1f5f9}p{margin:.65rem 0}</style>
<h1>Candidate event review</h1><p>Shared time axis per clip. Red marks the speed candidate. Slate marks the end of the proxy bin. Finger curl traces are individually scaled; blue index, green middle, orange ring, violet little.</p>
<p>Use the synchronized raw sample archive for manual verification. The figures contain no independent contact or snap evidence.</p>'''
    (OUT/"candidate-motion-review.html").write_text(page+"".join(cards),encoding="utf-8")


def hardware_audit(paths):
    runs=[]
    for source in paths:
        if source.stat().st_size==0:
            runs.append({"source":str(source),"batches":0,"state":"empty capture"})
            continue
        last_seq=None
        last_at=None
        gaps=0
        batches=0
        increments=[]
        layouts=Counter()
        limit_min=65535
        limit_max=0
        resets=0
        malformed=0
        with source.open(encoding="utf-8-sig") as stream:
            for line in stream:
                import json
                try:
                    row=json.loads(line)
                except json.JSONDecodeError:
                    malformed+=1
                    continue
                batch=np.asarray(row["samples"])
                layouts[str(tuple(batch.shape))]+=1
                limit_min=min(limit_min,int(batch.min()))
                limit_max=max(limit_max,int(batch.max()))
                seq,at=row["sequence"],row["band_timestamp_us"]
                if last_seq is not None:
                    if seq==last_seq+1 and at>last_at:
                        increments.append(at-last_at)
                    if seq>last_seq+1:
                        gaps+=seq-last_seq-1
                    if seq<=last_seq or at<=last_at:
                        resets+=1
                batches+=1
                last_seq,last_at=seq,at
        runs.append({"source":str(source),"batches":batches,"packet_layout_counts":layouts,
                     "observed_adc_min":limit_min,"observed_adc_max":limit_max,
                     "sequence_gaps_missing_batches":gaps,
                     "resets_or_nonmonotonic_packets":resets,"malformed_rows":malformed,
                     "band_clock_consecutive_samples":len(increments),
                     "interval_us_median":float(np.median(increments)) if increments else None,
                     "measured_hz":float(16e6/np.median(increments)) if increments else None,
                     "interval_us_p95":float(np.percentile(increments,95)) if increments else None})
    save("hardware-audit.json",{"bridge_supported":{"channels":8,"rate_hz":2048,"batch_samples":16,"adc_bits":16,
          "encoding":"unsigned little endian, interleaved by sample then channel","payload_bytes":256},
          "source":str(BASE/"bridge/src/emg.ts"),"historical_recordings":runs,
          "capability_16_channel":None,"volts_per_adc_count":None,"spatial_mapping_to_research":None,
          "historical_hardware_trials":str(TEACHER/"meta-real-band.json"),"fresh_live_probe":False})


def main():
    if len(sys.argv)>1 and sys.argv[1]=="--hardware-only":
        hardware_audit([Path(p) for p in sys.argv[2:]])
        return
    headers=[]
    source=BASE/".fastpath/emg2pose-bdf"
    local=list(source.glob("*.bdf"))
    for role,filename,stage,person in manifest():
        headers.append(header(source/(Path(filename).stem+".bdf")))
    save("research-bdf-headers.json",headers)
    emg_fields=[value for f in headers for key,value in f["fields"].items() if key.startswith("emg")]
    save("native-input-audit.json",{"research_native_recordings_local":len(local),"verified_pilot_headers":len(headers),
            "channels":16,"emg_order":[f"emg{i}" for i in range(16)],"sampling_rates_hz":sorted({int(v["samples_per_record"]) for v in emg_fields}),
            "units_reported_by_bdf":sorted({v["unit"] for v in emg_fields}),
            "bdf_prefilter_fields":sorted({v["prefilter"] for v in emg_fields}),
            "hardware_geometry":"Official sEMG-RD differential ring with electrodes 0 and 15 flanking the ulnar-side gap. Identical anatomical index layout for both wrists, reversed sensing polarity corrected in release. Exact anatomical positions unavailable.",
            "canonical_preprocessing":"Published 20–850 Hz analog passband, 40 Hz digital high pass, noise-floor standard deviation rescaled to one; left-hand polarity corrected in distribution.",
            "vemg2pose_input":"16 channels, 2000 Hz, native values as provided, first prediction after 1790 samples receptive-field warm-up, 80 sample feature step, no additional normalization.",
            "source_paper":"https://arxiv.org/html/2412.02725v1",
            "source_conversion":"https://ww2.nemar.org/dataset/nm000281?v=v1.0.0",
            "why_eight":"Task 001 deliberately selected alternating channels and interpolated to emulate the band data count, while keeping the checkpoint at 16 inputs. This did not modify the BDF recordings.",
            "checkpoint_sha256":sha(TEACHER/"model.safetensors")})
    hardware_audit([Path(p) for p in sys.argv[1:]])
    label_probe()


if __name__=="__main__":
    main()
