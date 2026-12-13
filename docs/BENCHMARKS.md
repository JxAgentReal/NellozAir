# NellozAir measurements

These are saved development measurements. I chose thresholds after inspecting replays. A new wearer and a new recording session still need a prospective test. I count a missed cue as FN and an extra detection as FP. A wrong gesture can count as both. F1 uses event counts. Window mAP ranks scores across thresholds. Lower perplexity means the model assigned more probability to the recorded labels on average.

## My band · six targeted gestures

I replayed 108 cues from one wearer. The 260 out-of-fold evaluation groups rounds into folds of 36, 35 and 37 cues. Each prediction uses a model fitted without that fold. The final deployed weights were refitted on all 108. Model selection saw these results. The table cannot establish 96% accuracy across 13 classes.

| Model | TP | FP | FN | Event F1 | Window mAP | Perplexity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [240](../benchmarks/focus260/all108-240.json) | 99 | 1 | 9 | 95.19% | 97.43% | 1.363 |
| [250](../benchmarks/focus260/all108-250.json) | 96 | 1 | 12 | 93.66% | 97.08% | 1.538 |
| [260 default](../benchmarks/focus260/diagnostic-default.json) | 101 | 1 | 7 | 96.19% | 97.30% | 1.323 |
| [260 selective](../benchmarks/focus260/diagnostic-selective.json) | 104 | 1 | 4 | 97.65% | 97.30% | 1.323 |

Selective confirmation reached 99.05% precision and 96.30% recall. Changing the confirmation rule affects which commands fire. The underlying score distribution stays the same.

| Cue | Hits / cues | Recall |
| --- | ---: | ---: |
| Two | 18 / 18 | 100% |
| Three | 17 / 18 | 94.44% |
| Ring tap | 15 / 16 | 93.75% |
| Wiggle | 18 / 20 | 90% |
| Curl | 20 / 20 | 100% |
| Extend | 16 / 16 | 100% |

## False commands and timing

In the [historical control replay](../benchmarks/focus260/diagnostic-selective.json), the full 260 refit hit 31/31 cues across the 13 classes with one extra little-finger tap. On the separate everyday segment it triggered three times. Combined TP 31, FP 4, FN 0, F1 93.94%. The everyday segment had 238.625 usable seconds after warm-up, with 1,909 overlapping windows. Seven of the eleven minutes of everyday data were used for training. [240](../benchmarks/focus260/control-day-240.json) triggered six times and [250](../benchmarks/focus260/control-day-250.json) five times on the everyday comparison. A short replay gives little evidence about a full working day.

[Worker timing](../benchmarks/focus260/verification.json) over 1,246 windows measured 38.91 ms median, 44.21 ms P95, 55.38 ms P99 and 81.61 ms maximum including worker communication. Startup took 7.84 s. Bluetooth transport, hand movement and Windows input delivery are outside this timing. For the six-gesture replay, cue-to-hit timing was 921 ms median and 1,462 ms P95. This includes human reaction to the cue.

## Public-data models

These are separate tasks. Most use preselected trials or windows. The six sources contribute 1,122 source-specific participant IDs. People may overlap between sources. Only emg2pose supplies the derived 13-class vocabulary.

| Source | IDs | Evaluation | Result |
| --- | ---: | --- | ---: |
| [EMG-EPN-612](../benchmarks/public_only/epn_peak.json) | 612 | 306 held out, 6 trial classes | 90.48% macro F1 |
| [putEMG](../benchmarks/public_only/put.json) | 44 | 5 folds, 8 classes | 39.79% macro F1 |
| [GRABMyo](../benchmarks/public_only/grab.json) | 43 | 8 held out, 4 classes | 57.07% macro F1 |
| [Özdemir](../benchmarks/public_only/ozdemir.json) | 40 | 8 held out, 3 classes | 65.38% macro F1 |
| [Meta FRL](../benchmarks/public_only/meta.json) | 100 | 20 held out, 9 classes | 30.99% macro F1 |
| [emg2pose](../benchmarks/public_only/pose_scores.json) | 193 | 158 train, 14 validation, 19 test, 2 quarantined | 29.17% window mAP, 34.15% macro F1 |

The pose head reads seven predicted frames of 20 joint angles. Kinematics and task blocks supplied proxy labels. Physical contacts and snaps lack independent confirmation. The research encoder expects 16 channels at 2 kHz. Interpolating the consumer band's eight channels cannot recover missing electrode measurements.

On an [older consumer-band replay](../benchmarks/public_only/band_eval.json), the public pose head at 0.50 and two frames hit 4/31 cues and produced 119 unwanted outputs in 298.7 seconds of everyday activity. At 0.90 and five frames it hit 0/31 with zero unwanted outputs. This older comparison has a different evaluation protocol from the 108-cue experiment.

The [report archive](../benchmarks) contains additional ablations, early checkpoints and pipeline timings. Personal identifiers, private paths and some detailed arrays have been removed. Missing values are unavailable. The [release manifest](../models/manifest.json) is authoritative for artifact integrity.
