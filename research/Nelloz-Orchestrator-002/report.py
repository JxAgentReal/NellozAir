import json
from pathlib import Path
from statistics import median

from extract import OUT, OLD, TEACHER, manifest, save


def load(name,default=None):
    p=OUT/name
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else default


def main():
    arms=("R0","R0_prior","R1","R2","R3","R4","R5","R6","I1","I2","I3","R0_I0","R0_I1")
    measured={arm:load(arm+".json") for arm in arms if (OUT/(arm+".json")).exists()}
    names={
        "R0":"Historical causal Nelloz head with interpolated-eight vemg2pose angles",
        "R0_prior":"Prior historical Nelloz head evaluated with the same causal interpolated-eight angles",
        "R0_I0":"Historical causal Nelloz head with native-sixteen vemg2pose angles and unchanged thresholds",
        "R0_I1":"Historical causal Nelloz head with zero-filled eight-of-sixteen vemg2pose angles and unchanged thresholds",
        "R1":"Native 16-channel raw-input causal CNN token encoder and TCN head",
        "R2":"Native 16-channel raw-input CNN token encoder and GRU head",
        "R3":"Native 16-channel vemg2pose predicted angles and derivatives",
        "R4":"Native 16-channel vemg2pose latent representation and derivatives",
        "R5":"Native 16-channel vemg2pose predicted angles and latent features",
        "R6":"Native 16-channel raw-input encoder fused with vemg2pose angles",
        "I1":"Retained eight research electrodes in their original slots with missing inputs zero filled",
        "I2":"Retained eight research electrodes with circular linear interpolation to sixteen",
        "I3":"Native eight-input research EMG model trained for gesture detection and pose regression"
    }
    for arm,row in measured.items():
        row["input_representation"]=names[arm]
        row["comparison_scope"]="448 ms downstream context. Frozen teacher additionally consumes its causal history. Training schedules match for fresh arms; different front ends and historical model budgets imply different total compute."
    err=load("pose-error.json",{})
    native=load("native-input-audit.json",{})
    native["units_interpretation"]="Headers say uV with generic HP0/LP1000 metadata. The publication documents rescaling to unit resting noise. No additional gain, digitizer conversion or filter was inferred from the BDF unit field."
    native["latest_completed_extraction"]=load("extraction.json")
    native["interpolation_cache_reproduction"]=load("interpolation-cache-verification.json")
    native["interpolation_caveat"]="Circular interpolation also crosses the documented research-ring gap between indices 15 and 0."
    hardware=load("hardware-audit.json",{})
    sessions=[r for r in hardware.get("historical_recordings",[]) if r.get("batches",0)]
    if sessions:
        hardware["historical_summary"]={"sessions":len(sessions),"packets":sum(r["batches"] for r in sessions),
          "batch_shape":["16 samples", "8 channels"],"median_of_session_timestamp_intervals_us":median(r["interval_us_median"] for r in sessions),
          "observed_adc_min":min(r["observed_adc_min"] for r in sessions),
          "observed_adc_max":max(r["observed_adc_max"] for r in sessions),
          "sequence_gaps_missing_batches":sum(r["sequence_gaps_missing_batches"] for r in sessions),
          "nonmonotonic_packets":sum(r["resets_or_nonmonotonic_packets"] for r in sessions)}
    checked=[]
    for arm,gesture in (("I0","R3"),("I1","I1"),("I2","I2"),("I3","I3")):
        check={"id":arm,"gesture_arm":gesture,"gesture_metrics":measured.get(gesture,{}).get("metrics"),
               "checkpoint_sha256":measured.get(gesture,{}).get("checkpoint_sha256"),
               "pose_error":err.get(arm)}
        if arm!="I0" and "I0" in err and arm in err:
            check["MAE_delta_vs_I0_rad"]=err[arm]["mean_MAE_rad"]-err["I0"]["mean_MAE_rad"]
            check["velocity_MAE_delta_vs_I0_rad_s"]=err[arm]["mean_velocity_MAE_rad_s"]-err["I0"]["mean_velocity_MAE_rad_s"]
        if "R3" in measured and gesture in measured:
            a,b=measured["R3"]["metrics"],measured[gesture]["metrics"]
            check["gesture_AP_delta_vs_I0"]=b["mAP_tie_grouped"]-a["mAP_tie_grouped"]
            check["event_F1_delta_vs_I0"]=b["F1"]-a["F1"]
        checked.append(check)
    curves={}
    for a in measured:
        c=load(a+"-curve.json")
        if c:
            curves[a]={"path":str(OUT/(a+"-curve.json")),"matched_validation_budgets":c["matched_validation_budgets"],
                       "fixed_grid_test_points":len(c.get("fixed_grid_test_sweep",[]))}
    mem=load("memory-results.json",{})
    native_mem=load("native-memory-results.json",{})
    proto=load("native-memory-support-manifest.json",load("memory-support-manifest.json",{}))
    stride=load("temporal-resolution.json",[])
    quality=load("label-quality.json",{})
    capture=load("independent-capture-protocol.json",{})
    split=manifest()
    blockers=[
        "Independent physical labels for all 13 gestures and untouched final-test participants are unavailable.",
        "The current consumer band and the research ring have no verified electrode correspondence, common voltage scale, or filter-equivalence calibration.",
        "The archived hardware captures verify the observed 8-channel mode. Other modes and maximum hardware capabilities are undetermined.",
        "The stride diagnostic uses a frozen raw-EMG head and held 64-ms proxy annotations, so it cannot establish true physical onset timing or rank every representation at finer strides.",
        "Independent within-person support and query sessions for all target classes are unavailable. K=50 has inadequate proxy support."
    ]
    missing=[i for i in arms if i not in measured]
    if missing:
        blockers.append("Missing completed classifier arms: "+", ".join(missing))
    if not stride:
        blockers.append("Finer-stride frozen-head replay has not produced complete metrics.")
    artifacts=[
        {"kind":"task_001_split_manifest","path":str(OLD/"split_manifest.json")},
        {"kind":"frozen_pose_checkpoint","path":str(TEACHER/"model.safetensors")},
    ]
    for p in sorted(OUT.iterdir()):
        if p.name not in ("report.json","raw-matrix.npy","raw-resolution.npy","__pycache__") and (p.is_dir() or p.suffix in (".json",".csv",".npz",".pt",".py",".html")):
            artifacts.append({"kind":p.suffix.lstrip(".") if p.is_file() else "feature_directory","path":str(p)})
    report={
        "task":"NELLOZ_ORCHESTRATOR_002","status":"partial",
        "native_input_audit":native,"hardware_stream_audit":hardware,"channel_ablation":checked,
        "matched_baseline":{"candidate":measured.get("R0"),"prior":measured.get("R0_prior"),
                            "frozen_native_input_swap":measured.get("R0_I0"),
                            "frozen_zero_fill_input_swap":measured.get("R0_I1"),
                            "manifest":str(OLD/"split_manifest.json"),
                            "split_people":{k:len({r[3] for r in split if r[0]==k}) for k in ("train","validation","test")},
                            "historical_test":True},
        "representation_benchmarks":[measured[a] for a in arms if a.startswith("R") and a in measured],
        "temporal_resolution_ablation":stride,
        "per_class_metrics":{a:r["per_class"] for a,r in measured.items()},
        "pose_error":err,"false_activation_operating_curves":curves,
        "label_quality":quality,
        "few_shot_results":{"cross_subject_native":native_mem,"cross_subject_historical_pose":mem,
                            "eligible_and_query_counts":{k:{"classes":v["order"],"n_query":len(v["query_event_ids"])} for k,v in proto.items()},
                            "personal_few_shot":None},
        "independent_capture_protocol":capture,
        "statistical_uncertainty":{"per_arm_subject_bootstrap_mAP_95pct":{a:e["subject_bootstrap_mAP_95pct"] for a,e in measured.items()},
                                    "paired_subject_bootstrap":load("paired-uncertainty.json")},
        "architecture_recommendation":{"selection":"suspended","deployment":False,"physical_band_evaluation_required":True},
        "blockers":blockers,"artifact_paths":artifacts,"production_files_modified":False
    }
    save("report.json",report)


if __name__=="__main__":
    main()
