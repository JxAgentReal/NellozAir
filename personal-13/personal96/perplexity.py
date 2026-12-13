"""Window-level perplexity of frozen Nelloz models before command filtering."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

root = Path(__file__).resolve().parent
result = {
    "metric": "exp(mean(-ln(probability of the reference label)))",
    "unit": "labeled EMG window, overlapping within each trial",
    "probabilities": "13 gesture classes plus background, no renormalization, before trigger policy",
    "exclusions": "unlabeled windows (-1)",
    "splits": {}
}
for tag in ("transfer", "current", "nodaily"):
    path = root / (tag + "-scores.npz")
    labels = json.loads((root / (tag + ".json")).read_text())["baseline"]["per_class"]
    names = list(labels)
    assert len(names) == 13 and names[0] == "point" and names[-1] == "extend-flow"
    with np.load(path) as arr:
        y, day = arr["labels"], arr["day"]
        assert np.all((y >= -1) & (y <= 13)) and np.all(y[day] == 13)
        masks = dict(gesture_only=(y >= 0) & (y < 13), gesture_session=(y >= 0) & ~day,
                     background_in_gesture_session=(y == 13) & ~day, daily=day, all_valid=(y >= 0))
        masks.update({name: y == i for i, name in enumerate(names)})
        sub = result["splits"][tag] = dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
            trials=sum(v["total"] for v in labels.values()), excluded=int(sum(y < 0)),
            windows={key:int(m.sum()) for key,m in masks.items()})
        for method in ("baseline", "candidate"):
            p = arr[method].astype(float)
            assert p.shape == (len(y), 14) and np.all(np.isfinite(p)) and np.all(p > 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-8)
            sub[method] = {}
            for key, mask in masks.items():
                target = p[mask, y[mask]]
                sub[method][key] = None
                if len(target):
                    nll = float(-np.log(target).mean())
                    sub[method][key] = dict(perplexity=float(np.exp(nll)), cross_entropy_nats=nll,
                                             mean_target_probability=float(target.mean()))
        print(tag, sub["trials"])
        for key in masks:
            if sub["windows"][key]:
                a, b = [sub[j][key]["perplexity"] for j in ("baseline", "candidate")]
                print(key, f"{a:.3f} {b:.3f} {(b/a-1)*100:.2f}%")
(root / "perplexity.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
