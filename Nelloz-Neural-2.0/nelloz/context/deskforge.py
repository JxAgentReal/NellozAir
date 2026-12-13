"""Reproduce the auxiliary click-effect corpus from DeskForge's compact indexes.

The target role is an observed property of the nominated click target. We use
it to predict the effect of clicking that element, never to infer the action
class of the click itself. Outcome fields and after-state keys are labels and
validation metadata only.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

from .datasets import HOST
from .schema import ROLES


SOURCE = "docling-project/DeskForge-1M"
REVISION = "7a3923760e65974825aba6f21073e4e146a361c5"
FILES = {
    "train": (30264161, "cb29a1f4c5c86870e733f3e798d2f0d2012b83c5d00c9c335285f8625fda9092"),
    "val": (426648, "4641f1fbf37eb50c33a3c88badad05748e6e6e704ade248bf7d9284e201a388e"),
    "test_app": (1590260, "e48fdac9ad177bed1bc034699023a14f55913fc35b1f9a748b900b97d2e70905"),
}
ROLE_ALIAS = {
    "pushbutton": "button", "togglebutton": "check", "button": "button", "command": "button",
    "checkbox": "check", "checkmenuitem": "menu", "radiomenuitem": "menu", "checkbutton": "check", "radiobutton": "check",
    "page tab": "tab", "tab": "tab", "pagetab": "tab", "pagetablist": "tab",
    "link": "link", "hyperlink": "link", "menu": "menu", "menuitem": "menu", "menubar": "menu",
    "menu item": "menu", "combo box": "edit", "entry": "edit", "edit": "edit", "passwordtext": "edit",
    "textbox": "edit", "editabletext": "edit", "searchbox": "edit", "combobox": "edit",
    "list": "list", "tree": "list", "listitem": "item", "treeitem": "item", "tablecell": "item",
    "cell": "item", "cellitem": "item", "row": "item", "columnheader": "item", "rowheader": "item",
    "tablecolumnheader": "item", "treetable": "list", "table": "list",
    "scrollbar": "slider", "slider": "slider", "spinbutton": "slider", "progressbar": "slider",
    "text": "text", "static": "text", "label": "text", "paragraph": "text",
    "document": "document", "documentframe": "document", "webarea": "document",
    "image": "image", "icon": "image", "panel": "pane", "pane": "pane", "group": "pane",
    "splitpane": "pane", "directorypane": "pane", "drawingarea": "pane", "scrollpane": "pane",
    "section": "pane", "frame": "window", "window": "window", "dialog": "dialog",
}


def role_for_aux(value):
    if not isinstance(value, str):
        return "unknown"
    key = value.strip().casefold().removeprefix("atspirole").removesuffix("control")
    return ROLE_ALIAS.get(key, ROLE_ALIAS.get("".join(ch for ch in key if ch.isalnum()), "unknown"))


def download(split, directory):
    # Published Git LFS content hashes are pinned, so a partial response or a
    # later revision is never mixed into an experiment.
    expected_size, sha = FILES[split]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"deskforge-{REVISION[:10]}-{split}.parquet"

    def valid(file):
        if not file.is_file() or file.stat().st_size != expected_size:
            return False
        with file.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == sha

    if valid(path):
        return path
    temp = path.with_suffix(".partial")
    base = f"{HOST}/datasets/{SOURCE}/resolve/{REVISION}/index/transitions/{split}.parquet"
    for attempt in range(7):
        try:
            headers = {"User-Agent": "NellozNeural/2.0 (DeskForge MIT index, no images)", "Accept-Encoding": "identity"}
            with urlopen(Request(base + ("?download=true" if attempt % 2 == 0 else ""), headers=headers),
                         timeout=30) as incoming, temp.open("wb") as target:
                total = 0
                while chunk := incoming.read(4 * 1024**2):
                    total += len(chunk)
                    if total > expected_size:
                        raise ValueError("Unexpected DeskForge payload size")
                    target.write(chunk)
            if not valid(temp):
                raise ValueError("DeskForge checksum differs from the published LFS hash")
            os.replace(temp, path)
            return path
        except (OSError, ValueError):
            if attempt == 6:
                temp.unlink(missing_ok=True)
                raise
            time.sleep(.25 * (attempt + 1))


def rows(path):
    import pyarrow.parquet as pq
    fields = ("before_key", "after_key", "action_type", "action_target_role", "effect", "transition_train_eligible")
    seen = set()
    skipped = Counter()
    aliases = Counter()
    batches = pq.ParquetFile(path).iter_batches(batch_size=8192, columns=list(fields))
    for batch in batches:
        for item in batch.to_pylist():
            if item["transition_train_eligible"] is not True:
                skipped["publisher_ineligible"] += 1
                continue
            before, after = item["before_key"], item["after_key"]
            if not isinstance(before, str) or not isinstance(after, str) or not before or before == after:
                skipped["invalid_pair"] += 1
                continue
            pair = before, after
            if pair in seen:
                skipped["duplicate_pair"] += 1
                continue
            seen.add(pair)
            effect = item["effect"]
            if not isinstance(effect, dict) or not isinstance(effect.get("changed"), bool):
                skipped["missing_observed_effect"] += 1
                continue
            kind = item["action_type"]
            if not isinstance(kind, str) or kind.lower() not in {"click", "double_click", "doubleclick", "right_click"}:
                skipped["other_action"] += 1
                continue
            role = role_for_aux(item["action_target_role"])
            if role == "unknown":
                aliases[str(item["action_target_role"])[:64]] += 1
            yield role, effect["changed"], skipped, aliases


def fit(directory):
    with ThreadPoolExecutor(max_workers=3) as pool:
        train, val, test = list(pool.map(lambda key: download(key, directory), ("train", "val", "test_app")))
    counts = defaultdict(lambda: [0, 0])
    total = 0
    skipped = aliases = {}
    for role, changed, skipped, aliases in rows(train):
        counts[role][int(changed)] += 1
        total += 1
    if not total:
        raise ValueError("No verified DeskForge click transitions")
    changed_total = sum(pos for _, pos in counts.values())
    base = changed_total / total
    strength = 40
    estimated = {role: (counts[role][1] + base * strength) / (sum(counts[role]) + strength) for role in ROLES}
    validation = [(role, changed) for role, changed, _, _ in rows(val)]
    if not validation:
        raise ValueError("No verified DeskForge validation transitions")
    slopes = (0., .25, .5, .75, 1.)
    scores = {slope: sum((base + slope * (estimated[role] - base) - changed) ** 2
                         for role, changed in validation) / len(validation) for slope in slopes}
    chosen = min(slopes, key=scores.get)
    table = {role: base + chosen * (estimated[role] - base) for role in ROLES}
    n = 0
    squared, prior_squared, log_loss = 0., 0., 0.
    for role, changed, _, _ in rows(test):
        p = min(.999999, max(.000001, table[role]))
        squared += (p - changed) ** 2
        prior_squared += (base - changed) ** 2
        log_loss -= math.log(p if changed else 1 - p)
        n += 1
    return {"source": SOURCE, "revision": REVISION, "license": "MIT", "kind": "automated_linux_click_effect",
            "train_examples": total, "validation_examples": len(validation), "test_app_examples": n,
            "role_effect_weight": chosen, "validation_brier": scores[chosen], "train_excluded": dict(skipped),
            "unmapped_roles": aliases.most_common(12), "changed_prevalence": base,
            "test_app_brier": squared / n if n else None, "test_app_global_prior_brier": prior_squared / n if n else None,
            "test_app_log_loss": log_loss / n if n else None, "role_counts": dict(counts),
            "role_prior": table, "file_hashes": {key: value[1] for key, value in FILES.items()}}
