"""Turn documented timestamped CSV exports plus a guide plan into local JSON."""
import argparse
from bisect import bisect_left
import codecs
import csv
import io
import json
import math
from pathlib import Path
import sys

from studio_model import identifier, profile, require, session, features


def read_capture(path, source, hz):
    times, rows = [], []
    with path.open("rb") as binary:
        encoding = "utf-16" if binary.peek(2).startswith((codecs.BOM_UTF16_LE,
                                                         codecs.BOM_UTF16_BE)) else "utf-8-sig"
        stream = io.TextIOWrapper(binary, encoding=encoding, newline="")
        reader = csv.reader(stream)
        header = next(reader, [])
        require(header and header[0] == "unix_ms", "Erste CSV-Spalte muss unix_ms heißen.")
        config = profile({"source": source, "synthetic": False, "channels": header[1:], "sample_hz": hz})
        for line, row in enumerate(reader, 2):
            require(len(row) == len(header), f"CSV-Zeile {line}: falsche Spaltenzahl.")
            time, *channels = map(float, row)
            require(math.isfinite(time) and all(math.isfinite(x) for x in channels) and
                    (not times or time > times[-1]),
                    f"CSV-Zeile {line}: Messwerte und Zeiten müssen endlich, Zeiten strikt steigend sein.")
            times.append(time)
            rows.append(channels)
    require(bool(times), "CSV enthält keine Messwerte.")
    return config, times, rows


def clip(times, rows, start, hz):
    period = 1000 / hz
    i = bisect_left(times, start)
    count = round(hz / 2)
    selected = times[i:i + count]
    require(len(selected) == count and 0 <= selected[0] - start <= period * 1.25,
            f"Um {start} ms fehlen CSV-Daten oder die Geräteuhr ist nicht synchron.")
    require(all(abs((b - a) - period) <= period * 0.45 for a, b in zip(selected, selected[1:])),
            f"Messlücke oder falsche Abtastrate um {start} ms.")
    return rows[i:i + count], math.floor(selected[0])


def read_plan(path):
    raw = path.read_bytes()
    encoding = "utf-16" if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
    return json.loads(raw.decode(encoding))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, type=Path)
    p.add_argument("--source", required=True, help="Stabile Profil-ID für Gerät, Einheiten und Vorverarbeitung")
    p.add_argument("--hz", required=True, type=int)
    p.add_argument("--output", type=Path, help="Neue UTF-8-JSON-Datei schreiben")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", type=Path, help="Im Studio exportierter abgeschlossener Aufnahmeplan")
    action.add_argument("--window-ms", type=int, help="Fensterstart für eine Übung, Unix-Zeit in ms")
    args = p.parse_args()
    try:
        config, times, rows = read_capture(args.csv, args.source, args.hz)
        if args.plan:
            plan = read_plan(args.plan)
            id_ = identifier(plan["session_id"])
            require(plan["format"] == "nelloz-plan-v1", "Aufnahmeplan v1 erwartet.")
            result = {"v": 1, "profile": config, "session_id": id_, "role": plan["role"], "trials": []}
            for trial in plan["trials"]:
                samples, start = clip(times, rows, trial["window_start_ms"], args.hz)
                result["trials"].append({"trial_id": trial["trial_id"], "label": trial["label"],
                                         "start_ms": start, "samples": samples})
            session(result)
        else:
            samples, _ = clip(times, rows, args.window_ms, args.hz)
            features(samples, config)
            result = {"v": 1, "profile": config, "samples": samples}
        rendered = json.dumps(result, ensure_ascii=True, allow_nan=False) + "\n"
        if args.output is None:
            sys.stdout.write(rendered)
        else:
            try:
                stream = args.output.open("x", encoding="utf-8")
            except FileExistsError as error:
                raise ValueError(f"Zieldatei existiert bereits: {args.output}. Einen neuen Namen wählen.") from error
            try:
                with stream:
                    stream.write(rendered)
            except (OSError, KeyboardInterrupt):
                args.output.unlink(missing_ok=True)
                raise
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        print(f"Import fehlgeschlagen: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
