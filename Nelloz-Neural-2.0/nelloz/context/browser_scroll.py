"""Separate scroll-intent specialist trained on licensed pre-action context."""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from urllib.parse import quote

from .datasets import HOST, REVISION, SOURCE, get_json, opaque, write_jsonl
from .schema import Action, Context, Gesture, Sample, bounded


WEB_LOG = re.compile(r"(?:BLVU/BLVU[1-8]|SU/SU[1-8])/\d+/web_logs/web_tab\d+(?:_\d+)?\.json\Z", re.I)


def convert_web_log(path, log):
    session = path.split("/web_logs/")[0]
    user = "/".join(session.split("/")[:2])
    rows = sorted((item for item in log.get("interactions", []) if isinstance(item.get("timestamp"), (float, int))),
                  key=lambda item: item["timestamp"])
    history = deque(maxlen=5)
    last_action = None
    last_scroll = float("-inf")
    old_dimensions = None
    start = rows[0]["timestamp"] if rows else 0
    focused = "unknown"
    for row in rows:
        time = row["timestamp"]
        kind = row.get("type")
        # A burst of DOM events can belong to a single physical scroll.
        eligible = kind == "scroll" and time - last_scroll >= 750
        negative = kind in {"mouse_click", "key_press", "input"} and time - last_scroll >= 750
        if (eligible or negative) and last_action is not None and 0 < time - last_action <= 8000:
            action = Action.SCROLL if eligible else Action.NONE
            flags = ("scroll",) if old_dimensions is True else ()
            context = Context("editing" if focused == "edit" else "reading", focused, "unknown", flags,
                              mode="desktop", accessibility=True, interaction_history=tuple(history),
                              elapsed=bounded((time - last_action) / 1000, 0, 5))
            yield Sample(context, Gesture(), action, opaque(session), SOURCE + "/browser",
                         "observed_scroll_vs_other", (time - start) / 1000,
                         opaque(user), opaque("chrome.exe"))
        if kind == "scroll":
            if eligible:
                history.append(Action.SCROLL.value)
                last_action = time
            last_scroll = time
            height, window = row.get("documentHeight"), row.get("windowHeight")
            if isinstance(height, (float, int)) and isinstance(window, (float, int)) and window > 0:
                old_dimensions = height > window + 1
        elif kind in {"page", "blur", "focus"}:
            element = row.get("element") or {}
            tag = str(element.get("tag", element.get("tagName", ""))).casefold()
            role = str(element.get("role", "")).casefold()
            if kind == "page":
                old_dimensions = None
                history.clear()
                last_action = None
            focused = "edit" if kind == "focus" and (tag in {"textarea", "input"} or role == "textbox") else "unknown"
        elif negative:
            last_action = time


def import_browser(output, progress=print):
    manifest = get_json(f"{HOST}/api/datasets/{SOURCE}/revision/{REVISION}?blobs=true", 18_000_000)
    if manifest.get("sha") != REVISION or (manifest.get("cardData") or {}).get("license") != "cc-by-4.0":
        raise ValueError("Unexpected browser data revision or license")
    files = sorted(row["rfilename"] for row in manifest["siblings"]
                   if WEB_LOG.fullmatch(row["rfilename"]) and 0 < row.get("size", 0) <= 2_000_000)
    counts = Counter()
    status = Counter()
    cache = Path(output).parent / ("web-" + REVISION[:10])
    cache.mkdir(parents=True, exist_ok=True)

    def load(name):
        from .datasets import read_jsonl
        target = cache / (opaque(name) + ".jsonl")
        if target.is_file():
            return list(read_jsonl(target))
        try:
            try:
                log = get_json(f"{HOST}/datasets/{SOURCE}/resolve/{REVISION}/{quote(name)}", 2_000_000)
            except (OSError, ValueError):
                log = get_json(f"{HOST}/datasets/{SOURCE}/raw/{REVISION}/{quote(name)}", 2_000_000)
            if not isinstance(log, dict) or not isinstance(log.get("interactions"), list):
                return None
            rows = list(convert_web_log(name, log))
            write_jsonl(target, rows)
            return rows
        except (OSError, ValueError, TypeError, AttributeError):
            return None

    def combined():
        seen = set()
        with ThreadPoolExecutor(max_workers=20) as pool:
            for i, rows in enumerate(pool.map(load, files), 1):
                if rows is None:
                    status["failed"] += 1
                else:
                    status["loaded"] += 1
                    for row in rows:
                        if row in seen:
                            continue
                        seen.add(row)
                        counts[row.target.value] += 1
                        yield row
                if i % 100 == 0:
                    progress(f"{i}/{len(files)} browser logs inspected")

    write_jsonl(output, combined())
    return {"source": SOURCE, "revision": REVISION, "license": "CC-BY-4.0", "files": dict(status),
            "counts": dict(counts), "examples": sum(counts.values()), "band_signals": 0}


def train_scroll(reference, expanded, browser, output, progress=print):
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    from threadpoolctl import threadpool_limits
    from .datasets import read_jsonl
    from .generalize import matrix, split_transfer, training_matrix
    from .model import Model, softmax
    from .models_local import ROBUST_MODEL, digest, safe_json
    from .robust import separate_validation
    from .train import SEED, calibrate, lower_bound, train_candidate
    from dataclasses import replace

    classes = [Action.NONE.value, Action.SCROLL.value]
    parts = split_transfer(*(list(read_jsonl(path)) for path in (reference, expanded)), SEED)
    tr, va, te, novel, extra_tr, extra_va, extra_te, extra_novel, _ = parts
    training = tr + extra_tr
    people = {row.user_id for row in training}
    chrome = opaque("chrome.exe")
    if chrome not in {row.app_id for row in training}:
        raise ValueError("Chrome is absent from the supervised training apps.")
    browser_fit = [row for row in read_jsonl(browser) if row.user_id in people]
    if not browser_fit:
        raise ValueError("No supplemental scroll events matched the training participants.")

    def binary(rows):
        return [row if row.target == Action.SCROLL else replace(row, target=Action.NONE) for row in rows]

    def labels(rows):
        return np.asarray([int(row.target == Action.SCROLL) for row in rows], dtype=int)

    select, temperature, calibration = separate_validation(va + extra_va, SEED)
    browser_select = [r for r in select if r.app_id == chrome]
    select = browser_select or select
    select_x, select_y = matrix(select), labels(select)
    temp_x, temp_y = matrix(temperature), labels(temperature)
    cal_x, cal_y = matrix(calibration), labels(calibration)

    def score(y, probs, threshold):
        calls = probs >= threshold
        flags = probs >= .5
        total, wins = int(calls.sum()), int((calls & (y == 1)).sum())
        return {"examples": len(y), "scroll_examples": int(y.sum()),
                "roc_auc": float(roc_auc_score(y, probs)) if len(set(y)) == 2 else None,
                "average_precision": float(average_precision_score(y, probs)) if y.any() else None,
                "accuracy_at_half": float((flags == y).mean()),
                "accepted": total, "precision": wins / total if total else None,
                "recall_accepted": wins / int(y.sum()) if y.any() else None,
                "precision_lower_95": lower_bound(wins, total),
                "false_positive_rate": float(calls[y == 0].mean()) if (y == 0).any() else None}

    candidates = {}
    with threadpool_limits(limits=1):
        for name, aux, augmentation in (("desktop", [], False), ("browser_transfer", browser_fit, False),
                                        ("browser_robust", browser_fit, True)):
            progress(f"Training {name}: {len(training)} desktop + {len(aux)} browser events.")
            x, y, _ = training_matrix(binary(training) + aux, classes, augmentation, SEED)
            # Browser DOM roles only partially match Windows UIA. Limit their
            # influence, but retain them as independently observed actions.
            weights = np.ones(len(x))
            weights[len(training):] = .45
            config = {"iterations": 52, "leaves": 23, "temporal_stats": True, "class_power": .27}
            artifact = train_candidate("gbdt", config, x, y, classes, SEED, group_weight=weights)
            model = Model(artifact)
            probabilities = model.probabilities(select_x)[:, 1]
            result = score(select_y, probabilities, 1.01)
            candidates[name] = (artifact, result)
        key = max(candidates, key=lambda item: candidates[item][1]["average_precision"] or 0)
        thresholds = {}
        for name, (weights, _) in candidates.items():
            model = Model(weights)
            weights["temperature"] = calibrate(model.logits(temp_x), temp_y)
            pp = Model(weights).probabilities(cal_x)[:, 1]
            cutoff = 1.01
            for value in np.r_[np.linspace(.65, .99, 35), .995, .999]:
                m = score(cal_y, pp, float(value))
                if m["accepted"] >= 100 and m["precision"] >= .99 and m["precision_lower_95"] >= .97:
                    cutoff = float(value)
                    break
            thresholds[name] = cutoff
            weights.update(threshold=cutoff, trained_gesture_sources=["missing"], deployment="shadow",
                           version="browser-scroll-v1", candidate=name)
        baseline = Model.load(ROBUST_MODEL)
        scopes = {"frozen_desktop": te, "frozen_unknown_apps": novel,
                  "additional_desktop": extra_te, "additional_unknown_apps": extra_novel,
                  "browser_desktop_recordings": [r for r in te + extra_te if r.app_id == chrome]}
        evaluation = {}
        for scope, rows in scopes.items():
            if not rows:
                continue
            x, y = matrix(rows), labels(rows)
            p = baseline.probabilities(x)
            baseline_p = p[:, baseline.classes.index(Action.SCROLL)]
            current = {"v3": score(y, baseline_p, 1.01)}
            for name, (weights, _) in candidates.items():
                model = Model(weights)
                current[name] = score(y, model.probabilities(x)[:, 1], thresholds[name])
            evaluation[scope] = current
    output = Path(output)
    for name, (artifact, _) in candidates.items():
        safe_json(output / f"{name}.json", artifact)
    picked = candidates[key][0]
    safe_json(output / "model.json", picked)
    report = {"selected": key, "desktop_train": len(training), "candidate_browser_train": len(browser_fit),
              "selected_browser_train": len(browser_fit) if key != "desktop" else 0,
              "real_band_training": 0, "selection": {n: m for n, (_, m) in candidates.items()},
              "thresholds": thresholds, "evaluation": evaluation, "data_sha256": digest(browser),
              "selection_kind": "average_precision", "deployment": "shadow", "seed": SEED}
    safe_json(output / "report.json", report)
    return report
