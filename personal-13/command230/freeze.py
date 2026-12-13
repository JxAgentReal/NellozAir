from pathlib import Path
import json,hashlib
here=Path(__file__).resolve().parent
base=here.parent
files="""command230/rest.joblib command230/policy-gate.json command230/engine.py command230/rest.py command230/live.py
focus220/motion/current-head.npz focus220/motion/calibration.json focus220/motion/policy.json focus220/motion/accept.json 
focus220/head551.npz focus220/head552.npz focus220/head553.npz focus220/ppl/policy.json focus220/lock.json
focus220/calibration.py focus220/motion_stream.py focus220/calibrated_stream.py focus220/motion_features.py
round100/full100.joblib three_stage/decision.joblib three_stage/mined.joblib three_stage/context.joblib
three_stage/stream.py three_stage/variants.json frozen67/personal-67.joblib grip68/short.joblib""".split()
(here/'checksums.json').write_text(json.dumps({f:hashlib.sha256((base/f).read_bytes()).hexdigest() for f in files},indent=2))
