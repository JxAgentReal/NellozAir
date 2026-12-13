# Model catalog

[Release v0.26.0](https://github.com/JxAgentReal/NellozAir/releases/tag/v0.26.0) carries 14 ZIP archives totaling 2,827,193,637 bytes. The [manifest](../models/manifest.json) lists 302 files, including checkpoints, auxiliary weights and configuration. Several files belong to a single model.

```powershell
py -3.13 models.py list
py -3.13 models.py runtime
py -3.13 models.py public
py -3.13 models.py all
py -3.13 models.py all --verify
```

Choose individual packs or use `all` for the entire archive. Add `--from-dir C:\Downloads` for offline installation from matching ZIPs. Modified files are protected unless you explicitly add `--replace`. Review provenance before loading any serialized Python model. Pickle and joblib can execute code.

| Pack | Purpose |
| --- | --- |
| runtime | Current three-seed 260 ensemble, adapters, rest and context classifiers, pose and fist profiles, fallback models |
| public | Public-only pose heads, vemg2pose teacher, dataset-specific EMG classifiers and background model |
| neural | Neural training checkpoints and earlier experimental heads |
| research | Pose, handwriting, representation and ablation experiments |
| context | Historical context and browser decision heads |
| studio | Earlier Studio models and profiles |
| early-1 through early-3 | Early personalized checkpoints and development baselines |
| round80-1 through round80-3 | Cross-validation and adaptation experiments around round 80 |
| round100-1 and round100-2 | Later personalized comparison models |

## Personalized path

The Windows selector `personal67` is a compatibility name. [Personal](../NellozAir-FastPath/nelloz/personal.py) tries enabled 260, then 230, then the older grip path. [Worker 260](../personal-13/focus260/worker260.py) receives 3,072 samples per channel, advances by 256 samples and combines model scores with motion, rest and context checks. [Selective confirmation](../personal-13/focus260/confirm260.py) filters candidate commands. No language model chooses Windows gestures.

The [training code](../personal-13/focus260) includes training, refitting, diagnosis and evaluation. Historical scripts depend on the original private recording layout, feature caches, research environments and split definitions. The installer reproduces inference. It cannot regenerate my private training data. Keep new evaluation sessions separate from calibration and model selection.

## Public-data path and licensing

The [public-data track](../personal-13/public_only) uses open research datasets independently of my personal training recordings. See the [source inventory](../personal-13/public_only/bundle.json) and [verification records](../benchmarks/Nelloz-Orchestrator-001). These models have different input requirements. Downloading them leaves the Windows model selection unchanged.

- [Meta emg2pose](https://github.com/facebookresearch/emg2pose) provides the pose research foundation. See the [CC BY-NC-SA 4.0 terms](../licenses/emg2pose.txt). NellozAir derives gesture targets, trains new heads and evaluates transfer to eight-channel input.
- [NeuroPose](https://huggingface.co/braindecode/NeuroPose-emg2pose) and [TinyMyo](https://huggingface.co/PulpBio/TinyMyo) are research references. TinyMyo carries CC BY-ND 4.0 terms. Its original weights are preserved. [TinyissimoMyo](https://huggingface.co/PulpBio/TinyissimoMyo) and [emg2qwerty](https://github.com/facebookresearch/emg2qwerty) provide additional upstream resources for experiments.
- [Kinesis attribution](../NellozAir-FastPath/bridge/LICENSE-KINESIS) covers the bridge components. The [Liquid license](../Nelloz-Neural-2.0/artifacts/context-v3-d1/LIQUID-LICENSE.txt) applies to the relevant Liquid components.
- External runtimes, original datasets, firmware and large third-party base downloads are separate. `.\nellozair.cmd setup-lfm` fetches LFM3-1.7B Q4 and its local runtime for text correction. `.\nellozair.cmd setup-stt` installs local Parakeet TDT 0.6B v3 INT8 dictation via sherpa-onnx. The archived [d1 backbone](https://huggingface.co/LiquidAI/d1-2B-ONNX) experiment requires its upstream resources.

Public availability alone grants no blanket redistribution or commercial license. Check each source's terms before reuse.
