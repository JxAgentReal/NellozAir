"""Resume emg2qwerty training while storing only one downloaded training session."""

import argparse
import contextlib
import json
import re
import shutil
import tarfile
from time import sleep
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from .transfer import Backbone, NATIVE_KEYS, atomic_save


URL = "https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz"
NATIVE_IDS = {key: i for i, key in enumerate(NATIVE_KEYS)}
SESSION_LIMIT = 150_000_000_000


def training_ids(config):
    text = config.read_text(encoding="utf-8").split("  train:", 1)[1]
    text = re.split(r"^  (?:val|test):", text, maxsplit=1, flags=re.M)[0]
    result = set(re.findall(r"^\s+session:\s+(\S+)", text, re.M))
    if not result:
        raise ValueError("Keine offiziellen emg2qwerty-Trainingssitzungen gefunden.")
    return result


def key_label(key):
    if key in ("Key.shift_l", "Key.shift_r"):
        key = "Key.shift"
    return NATIVE_IDS.get(key)


def native_examples(path):
    with h5py.File(path) as file:
        group = file["emg2qwerty"]
        data = group["timeseries"]
        clocks = data.fields("time")[:]
        events = sorted((float(e["start"]), key_label(e["key"])) for e in json.loads(group.attrs["keystrokes"]))
        events = [(stamp, label) for stamp, label in events if label is not None]
        if not events:
            return
        stamps = np.array([e[0] for e in events])
        labels = [e[1] for e in events]
        for start in range(0, len(clocks) - 8000, 8000):
            stop = start + 8000
            left, right = stamps.searchsorted([clocks[start], clocks[stop]])
            if left == right:
                continue
            left_context, right_context = min(start, 1800), min(len(clocks) - stop, 200)
            samples = data[start-left_context:stop+right_context]
            values = np.column_stack((samples["emg_left"], samples["emg_right"])).astype(np.float32)
            values = np.pad(values, ((1800-left_context, 200-right_context), (0, 0)))
            if np.isfinite(values).all():
                yield values, labels[left:right]


def batches(reader, batch_size):
    group = []
    for example in reader:
        group.append(example)
        if len(group) == batch_size:
            yield group
            group = []
    if group:
        yield group


def learn_session(network, optimizer, path, batch_size):
    losses, examples = [], 0
    for batch in batches(native_examples(path), batch_size):
        x = torch.from_numpy(np.stack([v for v, _ in batch]))
        lengths = [len(labels) for _, labels in batch]
        y = torch.tensor([label for _, labels in batch for label in labels], dtype=torch.long)
        logits = network.native(network(x)).log_softmax(dim=-1)
        loss = F.ctc_loss(logits, y, [logits.shape[0]] * len(batch), lengths,
                          blank=len(NATIVE_KEYS), zero_infinity=True)
        if not torch.isfinite(loss):
            raise ValueError("Native CTC loss is non-finite.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 2.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        examples += len(batch)
    if not examples:
        raise ValueError(f"No aligned native examples in {path.name}.")
    return examples, round(sum(losses) / len(losses), 4)


def run(root, batch_size, limit=None):
    reference = root / "reference"
    official = training_ids(reference / "generic.yaml")
    checkpoint = root / "emg2qwerty-continued.pt"
    staging = root / "native-staging"
    staging.mkdir(exist_ok=True)
    network = Backbone(reference)
    network.load_published(root / "generic.ckpt")
    network.train()
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-5)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu") if checkpoint.is_file() else {}
    completed = set(state.get("completed", ()))
    trained = state.get("examples", 0)
    if state:
        network.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    print(f"Official training split: {len(official)} sessions; already trained: {len(completed)}.", flush=True)

    def finish(path, stem):
        nonlocal trained
        count, loss = learn_session(network, optimizer, path, batch_size)
        trained += count
        completed.add(stem)
        atomic_save({"model": network.state_dict(), "optimizer": optimizer.state_dict(),
                     "completed": sorted(completed), "examples": trained}, checkpoint)
        path.unlink()
        print(f"{len(completed)}/{len(official)}: {stem}; {count} windows, CTC {loss}; source session removed.", flush=True)

    processed = 0
    for path in sorted(staging.glob("*.hdf5")):
        if path.stem in completed:
            path.unlink()
        elif path.stem in official:
            finish(path, path.stem)
            processed += 1
            if processed == limit:
                return

    if completed == official:
        return
    with contextlib.closing(urlopen(URL, timeout=60)) as response:
        with tarfile.open(fileobj=response, mode="r|gz", bufsize=1024 * 1024) as archive:
            for member in archive:
                filename = Path(member.name).name
                stem = Path(filename).stem
                if not member.isfile() or not filename.endswith(".hdf5") or stem not in official or stem in completed:
                    continue
                if member.size > SESSION_LIMIT or member.size > shutil.disk_usage(staging).free:
                    raise OSError("Die nächste Aufnahmedatei passt nicht in den Downloadbereich.")
                path = staging / filename
                pending = path.with_suffix(".partial")
                with archive.extractfile(member) as source, pending.open("wb") as target:
                    shutil.copyfileobj(source, target, 1024 * 1024)
                pending.replace(path)
                finish(path, stem)
                processed += 1
                if processed == limit or completed == official:
                    return
    missing = official - completed
    if missing:
        raise ValueError(f"{len(missing)} offiziell gelistete Sitzungen wurden im Archiv nicht gefunden.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--then-transfer", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    for attempt in range(5):
        try:
            run(args.root.resolve(), args.batch, args.limit)
            break
        except (URLError, TimeoutError, ConnectionError, EOFError, tarfile.ReadError) as error:
            if attempt == 4:
                raise
            print(f"Stream interrupted ({error}); retrying from the last saved session.", flush=True)
            sleep(10 * (attempt + 1))
    if args.then_transfer and args.limit is None:
        from .transfer_fit import run as fit
        fit(args.root.resolve())
