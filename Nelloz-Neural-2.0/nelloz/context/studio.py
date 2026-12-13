"""Terminal Training Studio, shared by Windows and reproducible headless runs."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import shlex
import shutil
import time

from .datasets import convert_structured, import_public, read_jsonl
from .learning import LearningStore
from .models_local import (CURRENT, DEFAULT_MODEL, ROOT, activate, bundled_model, digest, import_model,
                           metadata, rollback, safe_json, version_path)
from .schema import Action


STATE = ROOT / ".context"
PUBLIC = STATE / "reduced.jsonl"
PERSONAL = STATE / "personal.sqlite3"
LIVE = STATE / "live.json"


def print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def show_distribution(rows):
    counts = Counter(row.target.value for row in rows)
    if not counts:
        print("Keine Trainingsbeispiele.")
        return
    largest = max(counts.values())
    for action, count in counts.most_common():
        print(f"{action:20} {'#' * max(1, round(36 * count / largest)):36} {count:7}")
    print(f"Gesamt: {sum(counts.values())}")


def show_report(path, split):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    print(f"Modell: {report['selected']}  |  Auswertung: {split}")
    comparison = report["evaluation"][split]
    for key in ("rules", "gbdt", "mlp", "gated", "temporal"):
        row = comparison.get(key)
        if row:
            score = row["precision_accepted"]
            score_text = f"{score:.2%}" if score is not None else "keine Annahmen"
            print(f"{key:10} F1 {row['macro_f1']:.3f}  Präzision {score_text}  Abdeckung {row['coverage']:.2%}")
    print("\nLernkurve (Validierungs-F1)")
    for point in report["learning_curves"]:
        print(f"{point['examples']:7} {'#' * int(point['macro_f1'] * 35)} {point['macro_f1']:.3f}")
    result = comparison.get(report["selected"])
    if result:
        print("\nKonfusionsmatrix (Zeile: beobachtet, Spalte: vorhergesagt)")
        for label, values in zip(report["classes"], result["confusion_matrix"]):
            print(f"{label:20}" + "".join(f"{n:7}" for n in values))
        print("Spalten:", " | ".join(report["classes"]))
    print_json(report["performance"])


def show_generalization(path):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    print(f"Ausgewählt: {report['selected']}  |  Betrieb: {report['deployment']}")
    print_json(report["data"] if "data" in report else {"training_examples": report["training_examples"],
                                                       "partition": report["partition"]})
    for split, result in report["evaluation"].items():
        print(f"\n{split}: {result.get('available_rows', result.get('v1', {}).get('full', {}).get('examples', 0))} Beispiele")
        for version in ("v1", "v2", "v3", "deskforge"):
            for view, scores in result.get(version, {}).items():
                precision = scores["precision_accepted"]
                actionable = scores["precision_action_suggestions"]
                p = "—" if precision is None else f"{precision:.2%}"
                a = "—" if actionable is None else f"{actionable:.2%}"
                print(f"{version:10} {view:11}  Accuracy {scores['accuracy']:.2%}  F1 {scores['macro_f1']:.3f}  "
                      f"Präzision {p:>7}  Abdeckung {scores['coverage']:.2%}  "
                      f"Aktionspräzision {a:>7} (n={scores['accepted_action_suggestions']})")
    print_json(report["performance"])


def evaluate_qualification(model_path, holdout, public, reference):
    import numpy as np
    from .actions import accepts_scroll, is_scroll_gesture
    from .datasets import opaque
    from .encoder import encode
    from .model import Model
    from .train import lower_bound, metrics, partition
    model_path = Path(model_path)
    record = json.loads(model_path.read_text(encoding="utf-8"))
    if "real_band" not in record.get("trained_gesture_sources", []):
        raise ValueError("Das Modell wurde noch nicht mit realen Bandgesten trainiert.")
    store = LearningStore(holdout)
    try:
        real = list(store.samples())
    finally:
        store.close()
    if len(real) < 500 or len({s.session_id for s in real}) < 2:
        raise ValueError("Es fehlen mindestens 500 bestätigte Bandbeispiele aus unabhängigen Sitzungen.")
    if {opaque(s.session_id) for s in real}.intersection(record.get("personal_train_sessions", ())):
        raise ValueError("Trainingssitzungen dürfen nicht als Prüfung dienen.")
    model, base = Model.load(model_path), Model.load(reference)
    if Action.SCROLL not in model.classes:
        raise ValueError("Das Modell hat keine Scroll-Klasse.")
    shared = set(model.classes) & set(base.classes)
    *_, test, _novel, _users, _apps = partition(list(read_jsonl(public)), int(record.get("seed", 74217)))
    test = [s for s in test if s.target in shared]

    def public_f1(candidate):
        x = [encode(s.context, s.gesture) for s in test]
        y = np.asarray([candidate.classes.index(s.target) for s in test], dtype=int)
        return metrics(y, candidate.probabilities(x), list(candidate.classes), candidate.threshold)["macro_f1"]

    if not test:
        raise ValueError("Keine gemeinsamen Klassen für die Regression.")
    reference_f1, candidate_f1 = public_f1(base), public_f1(model)
    predictions = [(s, model.predict(s.context, s.gesture)) for s in real]
    accepted = [(s, p) for s, p in predictions if p.action == Action.SCROLL
                and accepts_scroll(p, model.threshold) and is_scroll_gesture(s.gesture)]
    correct = sum(s.target == Action.SCROLL for s, _ in accepted)
    bound = lower_bound(correct, len(accepted))
    result = {"sha256": digest(model_path), "real_band": True, "heldout": len(real),
              "accepted_scroll": len(accepted), "correct_scroll": correct,
              "scroll_precision_95pct_lower": bound, "reference_macro_f1": reference_f1,
              "candidate_macro_f1": candidate_f1, "regression_check": candidate_f1 >= reference_f1 - .02}
    safe_json(model_path.parent / "qualification.json", result)
    return result


def watch(path):
    print("Live Context und Gesten. Strg+C beendet die Anzeige.")
    previous = None
    try:
        while True:
            if path.is_file():
                data = path.read_text(encoding="utf-8")
                if data != previous:
                    print_json(json.loads(data))
                    previous = data
            time.sleep(.25)
    except KeyboardInterrupt:
        pass


def parser():
    p = argparse.ArgumentParser(prog="Nelloz Neural 2.0 Studio")
    p.add_argument("--store", type=Path, default=PERSONAL)
    p.add_argument("--versions", type=Path, default=CURRENT)
    sub = p.add_subparsers(dest="command")
    sub.add_parser("shell", help="Interaktives Terminal-Studio")
    imp = sub.add_parser("import-public", help="Lizenzierte öffentliche Desktop-Traces laden")
    imp.add_argument("--output", type=Path, default=PUBLIC)
    imp.add_argument("--sessions", type=int)
    imp.add_argument("--freeze", type=Path, help="Exakt das publizierte Sitzungsmanifest reproduzieren")
    imp.add_argument("--workers", type=int, default=12, choices=range(1, 25), metavar="1–24")
    conv = sub.add_parser("convert", help="Strukturierte JSONL-Daten normalisieren")
    conv.add_argument("input", type=Path)
    conv.add_argument("output", type=Path)
    conv.add_argument("--source", required=True)
    conv.add_argument("--license", required=True)
    stats = sub.add_parser("data", help="Klassenverteilung der Trainingsdaten")
    stats.add_argument("dataset", type=Path, nargs="?", default=PUBLIC)
    training = sub.add_parser("train", help="Modelle trainieren, abstimmen und vergleichen")
    training.add_argument("--dataset", type=Path, default=PUBLIC)
    training.add_argument("--personal", type=Path)
    training.add_argument("--out", type=Path, default=STATE / "training")
    training.add_argument("--seed", type=int, default=74217)
    training.add_argument("--fast", action="store_true")
    transfer = sub.add_parser("generalize", help="Mehr Daten und Störtests gegen eingefrorene Testgruppen")
    transfer.add_argument("--reference", type=Path, default=PUBLIC)
    transfer.add_argument("--expanded", type=Path, default=STATE / "expanded-a11y.jsonl")
    transfer.add_argument("--out", type=Path, default=STATE / "generalized")
    transfer.add_argument("--deskforge-cache", type=Path, default=STATE / "deskforge")
    transfer.add_argument("--skip-deskforge", action="store_true")
    robust = sub.add_parser("train-robust", help="Sequenzmerkmale und getrennte Konfidenzkalibrierung")
    robust.add_argument("--reference", type=Path, default=PUBLIC)
    robust.add_argument("--expanded", type=Path, default=STATE / "expanded-a11y.jsonl")
    robust.add_argument("--out", type=Path, default=STATE / "context-v3")
    robust.add_argument("--seed", type=int, default=74217)
    wide = sub.add_parser("train-wide", help="Breite Aktionsvorhersage mit getrennten Teilnehmern vergleichen")
    wide.add_argument("--dataset", type=Path, default=STATE / "expanded-a11y.jsonl")
    wide.add_argument("--reference", type=Path, default=ROOT / "artifacts/context-wide-v1/model.json")
    wide.add_argument("--out", type=Path, default=STATE / "context-wide-v2")
    blend = sub.add_parser("blend-wide", help="Aktionsmodelle gemeinsam kalibrieren")
    blend.add_argument("--dataset", type=Path, default=STATE / "expanded-a11y.jsonl")
    blend.add_argument("--reference", type=Path, default=ROOT / "artifacts/context-wide-v1/model.json")
    blend.add_argument("--challenger", type=Path, default=STATE / "context-wide-v2/model.json")
    blend.add_argument("--out", type=Path, default=STATE / "context-wide-v2")
    decision = sub.add_parser("train-decision", help="Kompaktes Aktionsmodell mit eingefrorenen d1-Kontextmerkmalen")
    decision.add_argument("--dataset", type=Path, default=STATE / "expanded-a11y.jsonl")
    decision.add_argument("--backbone", type=Path, default=STATE / "d1-2b")
    decision.add_argument("--reference", type=Path, default=ROOT / "artifacts/context-wide-v1/model.json")
    decision.add_argument("--out", type=Path, default=STATE / "context-v3-d1")
    web = sub.add_parser("import-browser", help="Öffentliche Browser-Scrollereignisse bereinigt importieren")
    web.add_argument("--output", type=Path, default=STATE / "public-browser.jsonl")
    scroll = sub.add_parser("train-browser-scroll", help="Browser-Scrollmodell trainieren und mit V3 vergleichen")
    scroll.add_argument("--reference", type=Path, default=PUBLIC)
    scroll.add_argument("--expanded", type=Path, default=STATE / "expanded-a11y.jsonl")
    scroll.add_argument("--browser", type=Path, default=STATE / "public-browser.jsonl")
    scroll.add_argument("--out", type=Path, default=STATE / "browser-scroll")
    report = sub.add_parser("report", help="Vergleich, Lernkurve, Konfusionsmatrix und Laufzeit")
    report.add_argument("file", type=Path, nargs="?", default=DEFAULT_MODEL.with_name("report.json"))
    report.add_argument("--split", choices=("test", "unseen_apps", "personal_heldout"), default="test")
    gen_report = sub.add_parser("generalization-report", help="Holdouts und Ausfälle von Kontextmerkmalen auswerten")
    gen_report.add_argument("file", type=Path, nargs="?", default=bundled_model().with_name("report.json"))
    sub.add_parser("inspect", help="Aktuellen Windows-Kontext erfassen")
    live = sub.add_parser("watch", help="Kontext, Geste und Vorhersage des laufenden Nelloz anzeigen")
    live.add_argument("file", type=Path, nargs="?", default=LIVE)
    sub.add_parser("session", help="Anleitung für eine freiwillige persönliche Sitzung")
    review = sub.add_parser("review", help="Mehrdeutige Fälle zuerst zur Bestätigung vorlegen")
    review.add_argument("--all", action="store_true")
    review.add_argument("--interactive", action="store_true", help="Fälle direkt nacheinander beschriften")
    review.add_argument("--limit", type=int, default=15)
    label = sub.add_parser("label", help="Nutzerabsicht für einen erfassten Fall bestätigen oder korrigieren")
    label.add_argument("id")
    label.add_argument("action", choices=[act.value for act in Action])
    export = sub.add_parser("export-personal", help="Bestätigte persönliche Beispiele exportieren")
    export.add_argument("file", type=Path)
    sub.add_parser("versions", help="Lokale Modellversionen anzeigen")
    importing = sub.add_parser("import-model", help="Modellversion lokal importieren")
    importing.add_argument("version")
    importing.add_argument("file", type=Path)
    importing.add_argument("--report", type=Path)
    activation = sub.add_parser("activate", help="Version für den nächsten Start auswählen")
    activation.add_argument("version")
    sub.add_parser("rollback", help="Zur zuvor ausgewählten Modellversion zurückkehren")
    outbound = sub.add_parser("export-model", help="Eine Modellversion exportieren")
    outbound.add_argument("version")
    outbound.add_argument("file", type=Path)
    qualify = sub.add_parser("qualify", help="Rollout an unabhängigen echten Banddaten prüfen")
    qualify.add_argument("model", type=Path)
    qualify.add_argument("holdout", type=Path)
    qualify.add_argument("--dataset", type=Path, default=PUBLIC)
    qualify.add_argument("--reference", type=Path, default=DEFAULT_MODEL)
    performance = sub.add_parser("benchmark", help="Live-Kontext und Modelllaufzeit ohne Eingabe messen")
    performance.add_argument("--model", type=Path, default=bundled_model())
    performance.add_argument("--output", type=Path)
    performance.add_argument("--count", type=int, default=40, choices=range(3, 501), metavar="3–500")
    motion = sub.add_parser("compare-motion", help="Standardzeiger und Experiment mit echter markierter Aufzeichnung vergleichen")
    motion.add_argument("trace", type=Path)
    return p


def dispatch(args):
    command = args.command
    if command == "import-public":
        if args.sessions is not None and args.sessions <= 0:
            raise ValueError("Die Sitzungszahl muss positiv sein.")
        frozen = json.loads(args.freeze.read_text(encoding="utf-8")) if args.freeze else None
        info = import_public(args.output, max_sessions=args.sessions, freeze=frozen, workers=args.workers)
        safe_json(args.output.with_suffix(".manifest.json"), info)
        print_json(info)
    elif command == "convert":
        info = convert_structured(args.input, args.output, args.source, args.license)
        safe_json(args.output.with_suffix(".manifest.json"), info)
        print_json(info)
    elif command == "data":
        show_distribution(read_jsonl(args.dataset))
    elif command == "train":
        from .train import train
        train(args.dataset, args.out, personal=args.personal, seed=args.seed, fast=args.fast)
        show_report(args.out / "report.json", "test")
    elif command == "generalize":
        from .generalize import run
        outcome = run(args.reference, args.expanded, args.out, aux_directory=args.deskforge_cache,
                      skip_aux=args.skip_deskforge, progress=lambda line: print(line, flush=True))
        print_json(outcome["data"])
        print(f"Ausgewählt: {outcome['selected']}. Bericht: {args.out / 'report.json'}")
    elif command == "train-robust":
        from .robust import run
        run(args.reference, args.expanded, args.out, seed=args.seed, progress=lambda line: print(line, flush=True))
        show_generalization(args.out / "report.json")
    elif command == "train-wide":
        from .wide import train_wide
        outcome = train_wide(args.dataset, args.reference, args.out, progress=lambda line: print(line, flush=True))
        for split, result in outcome["evaluation"].items():
            for name, scores in result["full"].items():
                print(f"{split} {name}  Accuracy {scores['accuracy']:.2%}  Macro-F1 {scores['macro_f1']:.3f}")
        print(f"Ausgewählt: {outcome['selected']}. Bericht: {args.out / 'report.json'}")
    elif command == "blend-wide":
        from .wide import blend_wide
        outcome = blend_wide(args.dataset, args.reference, args.challenger, args.out)
        print(f"Gewicht des neuen Modells: {outcome['selected']['weight']:.0%}. "
              f"Bericht: {args.out / 'report-blend.json'}")
    elif command == "train-decision":
        from .train_decision import train_decision
        outcome = train_decision(args.dataset, args.backbone, args.reference, args.out,
                                 progress=lambda line: print(line, flush=True))
        print(f"d1: {outcome['head_training_examples']} Trainingsbeispiele. Bericht: {args.out / 'report.json'}")
    elif command == "import-browser":
        from .browser_scroll import import_browser
        outcome = import_browser(args.output)
        outcome["sha256"] = digest(args.output)
        safe_json(args.output.with_suffix(".manifest.json"), outcome)
        print_json(outcome)
    elif command == "train-browser-scroll":
        from .browser_scroll import train_scroll
        outcome = train_scroll(args.reference, args.expanded, args.browser, args.out,
                               progress=lambda line: print(line, flush=True))
        print_json(outcome)
    elif command == "report":
        show_report(args.file, args.split)
    elif command == "generalization-report":
        show_generalization(args.file)
    elif command == "inspect":
        from .windows_context import WindowsContext
        context = WindowsContext()
        try:
            snapshot = context.inspect()
            print_json({"context": asdict(snapshot.context), "window_available": bool(snapshot.window),
                        "event_hooks": getattr(context, "hooks_available", False), "error": context.error})
        finally:
            context.close()
    elif command == "watch":
        watch(args.file)
    elif command == "session":
        print("Wähle drei Anwendungen mit unterschiedlichen UI-Rollen. Halte den Daumen kurz und drehe die Hand "
              "in beide Richtungen. Übe Scrollen, Öffnen und eine absichtliche Nicht-Aktion. "
              "Bestätige die eigene Absicht danach mit review und label.")
        print("Zum Start: nellozair.cmd run --context shadow --learn-context .context/personal.sqlite3 "
              "--context-inspector .context/live.json")
    elif command in {"review", "label", "export-personal"}:
        db = LearningStore(args.store)
        try:
            if command == "review":
                for identity, pred, confidence, margin, label, quality in db.review(args.limit, pending=not args.all):
                    print(f"{identity}  {pred:20} {confidence:.1%} Abstand {margin:.1%} "
                          f"{label or 'offen'} {quality or ''}")
                    if args.interactive:
                        details = db.details(identity)
                        if details:
                            print_json(details)
                        answer = input("Eigene Absicht als Aktionsname, Enter überspringt, q beendet: ").strip()
                        if answer == "q":
                            break
                        if answer:
                            try:
                                db.label(identity, Action(answer))
                            except ValueError:
                                print("Unbekannter Aktionsname. Der Fall bleibt unverändert.")
            elif command == "label":
                if not db.label(args.id, args.action):
                    raise ValueError("Unbekannte Interaktion.")
                print("Label gespeichert.")
            else:
                db.export(args.file)
        finally:
            db.close()
    elif command == "versions":
        state = metadata(args.versions)
        state["versions"] = sorted(path.parent.name for path in args.versions.glob("*/manifest.json"))
        print_json(state)
    elif command == "import-model":
        print(import_model(args.versions, args.version, args.file, args.report))
    elif command == "activate":
        print(activate(args.versions, args.version))
    elif command == "rollback":
        print(rollback(args.versions) or "mitgeliefertes Modell")
    elif command == "export-model":
        source = version_path(args.versions, args.version) / "model.json"
        from .model import Model
        Model.load(source)
        shutil.copyfile(source, args.file)
    elif command == "qualify":
        print_json(evaluate_qualification(args.model, args.holdout, args.dataset, args.reference))
    elif command == "benchmark":
        from .evaluate import benchmark_live
        values = benchmark_live(args.model, args.count)
        if args.output:
            safe_json(args.output, values)
        print_json(values)
    elif command == "compare-motion":
        from .evaluate import compare_motion
        print_json(compare_motion(args.trace))


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.command in (None, "shell"):
        print("Nelloz Neural 2.0 · Training Studio. help zeigt Befehle. exit beendet.")
        while True:
            try:
                line = input("nelloz-studio> ").strip()
                if line in {"exit", "quit"}:
                    return 0
                if line in {"help", "?"}:
                    p.print_help()
                elif line:
                    command = p.parse_args(shlex.split(line))
                    if command.command not in (None, "shell"):
                        dispatch(command)
            except (EOFError, KeyboardInterrupt):
                return 0
            except SystemExit:
                continue
            except (RuntimeError, ValueError, OSError, ImportError) as error:
                print(f"Nelloz Studio: {error}")
    try:
        dispatch(args)
        return 0
    except (RuntimeError, ValueError, OSError, ImportError) as error:
        print(f"Nelloz Studio: {error}")
        return 1
