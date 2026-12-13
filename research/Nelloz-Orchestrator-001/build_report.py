import json
from pathlib import Path

import numpy as np

from evaluate import load
from pilot import OUT, BASE, TEACHER, POSES, CHECKSUM, write


def main():
    rows=load("evaluated_experiments.json",[])
    data=load("extended_dataset_audit.json",load("dataset_audit.json"))
    if extra:=load("alignment-audit.json"):
        data["duplicates"]["signal_signature_evidence"]=str(OUT/"alignment-audit.json")
        data["duplicates"]["identical_quantized_cross_fold_groups"]=len(extra["identical_cross_fold_segment_groups"])
        data["annotation_quality"]["stage_gate_filtered_frames"]=extra["candidate_frames_suppressed_by_stage_on_pilot"]
    neuropose=load("neuropose-verification.json",{})
    tiny=load("tinymyo-verification.json",{})
    meta=load("meta-official-verification.json",[])
    original_by_arch={Path(r["official_archive_member"]).stem.removeprefix("regression_"):r for r in meta}
    models=[
        {"id":"vemg2pose","architecture":"strided temporal depthwise separable encoder, 64-dimensional latent, two-layer recurrent 512-wide hybrid position/velocity decoder",
         "checkpoint":str(TEACHER/"model.safetensors"),"sha256":CHECKSUM,"revision":"2a664d1ac40cb6b494018caa890ead1845b95c49",
         "license":"CC-BY-NC-SA-4.0","sample_rate_hz":2000,"input_channels":16,
         "normalization":"BDF physical amplitude decoded and used directly; no per-window z-scoring. Evaluation discards odd electrodes and interpolates back to 16.",
         "sources":["https://huggingface.co/braindecode/VEMG2Pose-emg2pose","https://github.com/facebookresearch/emg2pose"],
         "original_verification":original_by_arch.get("vemg2pose")},
        {"id":"NeuroPose","architecture":"2D convolutional encoder, five residual groups, temporal and electrode upsampling decoder, 20-dimensional linear readout",
         "checkpoint":str(OUT/"NeuroPose-emg2pose.safetensors"),"license":"CC-BY-NC-SA-4.0",
         "sample_rate_hz":2000,"input_channels":16,"normalization":"Same BDF physical inputs and electrode mapping as vemg2pose.",
         "sources":["https://huggingface.co/braindecode/NeuroPose-emg2pose","https://github.com/facebookresearch/emg2pose"],
         "original_verification":original_by_arch.get("neuropose"),**neuropose},
        {"id":"TinyMyo","architecture":"8-layer bidirectional masked-reconstruction transformer, 3 attention heads, 192-wide latent, 20 samples per patch",
         "checkpoint":str(OUT/"TinyMyo.safetensors"),"license":"Checkpoint CC-BY-ND-4.0; BioFoundation source Apache-2.0.",
         "sample_rate_hz":2000,"input_channels":16,"window_samples":1000,
         "normalization":"Per-channel min-max, 20–450 Hz bandpass and 50 Hz notch. This pilot uses forward-only filtering and the even-channel remap. Public pretraining preprocessing uses forward-backward filtering.",
         "sha256":tiny.get("checkpoint_sha256"),
         "sources":["https://huggingface.co/PulpBio/TinyMyo","https://github.com/pulp-bio/BioFoundation"],**tiny},
    ]
    historical={"mAP":0.3098826153846153,"TP":809,"FP":1201,"FN":1693,
                "evidence_path":str(TEACHER/"paired-causal-heads.json"),
                "protocol":"Previously inspected benchmark; different sample selection."}
    by_run={}
    for r in rows:
        by_run.setdefault(r["run"],{})[r["id"]]=r
    main_run=by_run.get("matched-pose",by_run["experiments"])
    comparing={}
    if all(k in main_run for k in ("A","B1")):
        a,b=(main_run[k]["metrics"] for k in ("A","B1"))
        comparing["oracle_minus_pose_only_mAP"]=a["mAP"]-b["mAP"]
    if "C3" in main_run:
        c=main_run["C3"]["metrics"]
        comparing.update(C3_minus_B1_mAP=c["mAP"]-b["mAP"],C3_minus_B1_event_F1=c["F1"]-b["F1"])
    if "B2" in main_run:
        comparing["B2_minus_B1_mAP"]=main_run["B2"]["metrics"]["mAP"]-b["mAP"]
    t=by_run.get("matched-tiny",{})
    if all(k in t for k in ("B1","C1","C2")):
        for arm in ("C1","C2"):
            comparing[arm+"_minus_B1_micro_pilot_mAP"]=t[arm]["metrics"]["mAP"]-t["B1"]["metrics"]["mAP"]
    embed=load("embedding_results.json",{})
    artifact_names={
        "audit":"extended_dataset_audit.json","alignment_audit":"alignment-audit.json",
        "exact_labels":"exact_sample_labels.npz","raw_fingerprints":"pilot_raw_fingerprints.json",
        "experiments":"evaluated_experiments.json","main_split":"split_manifest.json",
        "tiny_split":"tiny-split-manifest.json","motion_embeddings":"motion-embeddings.npz",
        "embedding_event_manifest":"embedding_event_manifest.json","embedding_config":"embedding_config.json",
        "embedding_support":"few_shot_support_draws.json","embedding_results":"embedding_results.json",
        "ckpt_verification":"meta-official-verification.json","pose_config":"reproduction.json",
        "joint_error":"joint_errors.json","pose_feature_runtime":"pose-extraction-runtime.json",
        "tiny_feature_runtime":"tiny-runtime.json","paired_effects":"paired-representation-evidence.json"}
    artifacts=[{"kind":k,"path":str(OUT/v)} for k,v in artifact_names.items() if (OUT/v).exists()]
    for name in ("pilot.py","representations.py","tinymyo_probe.py","embedding_probe.py",
                 "evaluate.py","audit_alignment.py","verify_meta.py","paired_evidence.py","build_report.py"):
        artifacts.append({"kind":"reproduction_script","path":str(OUT/name)})
    for r in rows:
        for key in ("prediction_path","event_path","checkpoint_path"):
            if r[key]:
                artifacts.append({"kind":key,"path":r[key]})
    for name in ("pose_features","tiny_features","contrastive-projection.pt","TinyMyo-config.json",
                 "NeuroPose-emg2pose-config.json","tinymyo_pretraining_data_reference.py",
                 "meta-official-checkpoints.tar.gz","neuropose_reference.py"):
        if (OUT/name).exists():
            artifacts.append({"kind":"supporting_evidence","path":str(OUT/name)})
    blockers=[
        "No independent gesture intent, finger-contact, snap-audio annotations or aligned physical-band examples covering the 13 target classes.",
        "The official test-subject recordings were previously inspected. Novel testing subjects with independent physical annotations and documented absence from all encoders' pretraining were unavailable.",
        "TinyMyo's public default pretraining program can use official EMG2Pose test files, and exact checkpoint training-window provenance is unavailable.",
        "All classification windows were derived from the simulated band electrode layout. Live recognition latency and physical false activations remain unmeasured.",
        "NeuroPose uses offline future context and was not benchmarked as a strict prefix-only encoder.",
    ]
    missing=[k for k in ("A","B1","B2","C1","C2","C3") if not any(r["id"]==k for r in rows)]
    if missing:
        blockers.append("Missing completed arms: "+", ".join(missing))
    for r in rows:
        r["metrics"]["live_end_to_end_latency_p50_ms"]=None
        r["metrics"]["live_end_to_end_latency_p95_ms"]=None
        r["metrics"]["independently_annotated_false_activations_per_hour"]=None
    doc={"task":"NELLOZ_ORCHESTRATOR_001","status":"partial","environment":load("environment.json",{}),
         "dataset_audit":data,"models":models,"experiments":rows,
         "embedding_evaluation":{"method":"EMBridge-inspired supervised contrastive motion probe on frozen predicted pose clips. Three held-out gestures were excluded from head training, including their labeled context frames.",
             "known_prototypes":{k:x["known_prototypes"] for k,x in embed.items()},
             "source":"https://machinelearning.apple.com/research/embridge","event_examples_use_single_labels":True,
             "unknown_scope":"Held-out labeled proxy events only. Rejection of everyday activity or unprompted rest was not measured.",
             "few_shot_scope":"K=10 covers only classes with at least 10 support events. K=20 is unavailable. Repeated support draws do not constitute independent test sets.",
             "evidence_path":str(OUT/"embedding_results.json")},
         "few_shot_results":{k:x["few_shot"] for k,x in embed.items()},
         "unknown_rejection_results":{k:x["unknown_rejection"] for k,x in embed.items()},
         "bottleneck_evidence":{
             "historical_baseline":historical,"measured_proxy_effects":comparing,
             "paired_subject_bootstrap":load("paired-representation-evidence.json"),
             "oracle_is_circular":True,"independent_physical_event_truth_count":0,
             "conclusion":"Kinematic proxy supervision is the limiting evidence for physical 13-class recognition. On those proxies, estimated angles lose information relative to target-generating mocap angles; the optimum physical representation is undetermined.",
             "data_evidence_path":str(OUT/"extended_dataset_audit.json"),
             "experimental_evidence_path":str(OUT/"evaluated_experiments.json")},
         "recommended_next_experiment":{"protocol":"Capture synchronized event annotations with a real Nelloz band on new subjects. Use independent video labels, synchronized contact/audio for tap/snap, and complete negative activity periods. Preregister a held-out participant/session set. Compare B1 angles alone, uncompressed C3 fusion, and a raw EMG temporal branch at matched false-activation rates. Record physical onset-to-decision latency.",
                                      "deploy":False},
         "blockers":blockers,"artifacts":artifacts,"production_files_modified":False}
    write("report.json",doc)


if __name__=="__main__":
    main()
