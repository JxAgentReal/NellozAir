from collections import Counter, defaultdict
from hashlib import blake2b
import json
from pathlib import Path

import numpy as np

from pilot import OUT, BASE, CTX, POSES, FINGER_BIN, read_bdf, write
from emg2pose_data import targets
from train_hand_pose import pose_candidates, pose_labels


def main():
    manifest=json.loads((OUT/"split_manifest.json").read_text())["records"]
    sample=[]
    labels=[]
    roles=[]
    records=[]
    signatures=defaultdict(set)
    ambiguous=Counter()
    counts=Counter()
    for r,(fold,path,stage,subject) in enumerate(manifest):
        with np.load(path) as pack:
            at=pack["frame"]
            y=pack["truth"]
        emg,joints=read_bdf(BASE/".fastpath/emg2pose-bdf"/(Path(path).stem+".bdf"))
        start=at[:,None]-np.arange(CTX-1,-1,-1)[None,:]*FINGER_BIN
        indices=start[:,:,None]+np.arange(FINGER_BIN)
        actual=np.median(np.nan_to_num(joints[indices]),axis=2)
        for i,window in enumerate(actual):
            possible=pose_candidates(targets(window))[-1]
            for j in range(7,11):
                counts[POSES[j]]+=int(possible[j])
                ambiguous[POSES[j]]+=int(possible[j] and not y[i,j])
        for start_sample in range(0,len(emg)-2000,1000):
            segment=emg[start_sample:start_sample+2000:32]
            if np.std(segment)<1e-8:
                continue
            scaled=(segment-segment.mean())/segment.std()
            normalized=np.round(scaled*64).clip(-127,127).astype(np.int8)
            signatures[blake2b(normalized.tobytes(),digest_size=16).hexdigest()].add(r)
        sample.append(at)
        labels.append(y)
        roles.append(np.repeat(fold,len(y)))
        records.append(np.full(len(y),r,dtype=np.int32))
    repeated=[sorted(v) for v in signatures.values() if len(v)>1]
    cross=[same for same in repeated if len({manifest[i][0] for i in same})>1]
    np.savez_compressed(OUT/"exact_sample_labels.npz",proxy_labels=np.concatenate(labels),
                        label_bin_start_sample=np.concatenate(sample),record_id=np.concatenate(records),
                        role=np.concatenate(roles),rate_hz=2000,gesture_order=np.array(POSES))
    write("alignment-audit.json",{"stage_filtered_proxy_candidates":dict(counts),
                                 "candidate_frames_suppressed_by_stage_on_pilot":dict(ambiguous),
                                 "quantized_signature_scope":"1-second EMG snippets at 0.5-second hops, exact comparison of quantized scaled waveform; phase-shifted or noisy copies may be missed",
                                 "unique_signatures":len(signatures),"identical_cross_record_segment_groups":repeated,
                                 "identical_cross_fold_segment_groups":cross})


if __name__=="__main__":
    main()
