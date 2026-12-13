"""Local JSONL input for already recognized Nelloz gestures."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

from nelloz import Lexicon, Session


DEMO_FILE = Path(__file__).with_name("beispiel.jsonl")
DEMO_EXPECTED = "Wir gehen essen."


def emit(record):
    print(json.dumps(record, ensure_ascii=True), flush=True)


def snapshot(session):
    return {
        "mode": session.mode,
        "page": session.page,
        "pending": session.pending,
        "draft": session.draft,
        "query": session.query,
        "candidates": session.candidates,
        "selected": session.selected if session.candidates else None,
        "output": session.output,
        "speech_requested": session.speech,
        "status": session.status,
    }


def replay(lines, session, *, dry_run=False, report=emit):
    count = 0
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            confirmed = session.feed(event)
        except (ValueError, RecursionError) as error:
            raise ValueError(f"Zeile {number}: {error}") from error
        count += 1
        record = {"type": "state", "line": number, "state": snapshot(session)}
        if confirmed is not None:
            record.update(type="would_confirm" if dry_run else "confirmed", text=confirmed)
        report(record)
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description="Nelloz: erkannte Gesten lokal als JSONL einlesen.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", metavar="DATEI", help="UTF-8-Datei; - liest von stdin")
    source.add_argument("--demo", action="store_true", help="Mitgeliefertes Beispiel offline prüfen")
    parser.add_argument("--dry-run", action="store_true", help="Bestätigungen als Vorschau ausgeben")
    parser.add_argument("--learned", type=Path, help="Kürzeldatei ausdrücklich lesen und speichern")
    options = parser.parse_args(argv)
    if options.learned is not None and (options.dry_run or options.demo):
        parser.error("--learned ist mit --dry-run oder --demo nicht verfügbar.")
    try:
        session = Session(Lexicon(options.learned))
        if options.input == "-":
            sys.stdin.reconfigure(encoding="utf-8-sig")
            source_stream = nullcontext(sys.stdin)
        else:
            path = DEMO_FILE if options.demo else Path(options.input)
            source_stream = path.open(encoding="utf-8-sig")
        with source_stream as lines:
            count = replay(lines, session, dry_run=options.dry_run or options.demo,
                           report=(lambda _record: None) if options.demo else emit)
        if options.demo:
            if count != 13 or session.output != DEMO_EXPECTED or session.draft or session.pending:
                print("Demo fehlgeschlagen: Unerwarteter Endzustand.", file=sys.stderr)
                return 1
            print(f"Demo OK · {count} Ereignisse · WGE: zweiter Kandidat · {session.output}")
        else:
            emit({"type": "end", "events": count, "dry_run": options.dry_run,
                  "state": snapshot(session)})
    except (OSError, ValueError) as error:
        print(f"Replay fehlgeschlagen: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Replay abgebrochen.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
