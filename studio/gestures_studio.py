"""Local, reviewable Nelloz 13-class capture. One continuous packet journal per run."""
from collections import Counter
import json
from pathlib import Path
from random import SystemRandom
import re
from threading import RLock, Thread, Event
from time import time
from uuid import uuid4

from hand_studio import CATALOG, signal_quality
from band_lessons import SETS, LENGTH, observe
from studio_model import BAND_HZ, integer, obj, require
from studio_semg import BandCapture, FRAME_SAMPLES, PERIOD_US

# Canonical indices match nelloz.hand_pose.POSES. Legacy Studio IDs remain intact.
ROWS = (
    ("point", "point", "Zeigen", "Nur den Zeigefinger nach vorn strecken. Die anderen Finger bleiben gebeugt.", "1000"),
    ("peace", "peace", "Peace", "Zeige- und Mittelfinger zum V spreizen. Ringfinger und kleinen Finger beugen.", "1100"),
    ("grip", "fist", "Faust", "Alle Finger locker zur Faust schließen. Den Daumen außen lassen.", "0000"),
    ("spread", "open", "Hand öffnen", "Die ganze Hand öffnen und alle fünf Finger spreizen.", "1111"),
    ("one", "count-one", "Eins", "Nur den kleinen Finger strecken. Die anderen Finger bleiben gebeugt.", "0001"),
    ("two", "count-two", "Zwei", "Kleinen Finger und Ringfinger gemeinsam strecken.", "0011"),
    ("three", "count-three", "Drei", "Kleinen Finger, Ringfinger und Mittelfinger strecken. Zeigefinger beugen.", "0111"),
    ("little-tap", "little", "Kleiner Finger", "Mit der Kuppe des kleinen Fingers einmal den Daumen antippen und lösen.", "1110"),
    ("ring-tap", "ring", "Ringfinger", "Mit der Kuppe des Ringfingers einmal den Daumen antippen und lösen.", "1101"),
    ("middle-snap", "snap", "Schnipsen", "Einmal mit Mittelfinger und Daumen schnipsen. Danach die Hand lockern.", "1011"),
    ("wiggle", "wiggle", "Finger wackeln", "Die Finger locker nacheinander bewegen, wie beim ungeduldigen Trommeln.", "1111"),
    ("curl-flow", "zoom-in", "Heranwinken", "Handfläche nach oben. Die vier Finger einmal in einer fließenden Bewegung zu dir rollen.", "0000"),
    ("extend-flow", "zoom-out", "Wegwinken", "Handfläche nach oben, Finger locker eingerollt. Alle vier Finger einmal von dir weg strecken.", "1111"),
)
GESTURES = {name: dict(id=name, legacy=legacy, title=title, instruction=text, fingers=fingers,
                       intent=CATALOG[legacy]["intent"], hold=i < 7 or name == "wiggle")
            for i, (name, legacy, title, text, fingers) in enumerate(ROWS)}
REST = "everyday"
TARGET = 20
NEGATIVE_MS = 15_000
ACTION_MS = 1800
PRE_MS = 800
LOCK = RLock()
ID = re.compile("[a-f0-9]{32}")
RANDOM = SystemRandom()


def now_ms():
    return round(time() * 1000)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def folder(root, role):
    if role=="custom": return Path(root)/"gestures13"/"custom"
    if role=="blind67":
        return Path(root)/"independent"/"frozen67"
    if role=="train":
        return Path(root)/"gestures13"/"continuation"
    if role in SETS:
        return Path(root) / "band_lessons" / role
    require(role in ("train", "check"), "Wähle Training oder Prüfung.")
    return Path(root) / "gestures13" / role


def summaries(root, role):
    directory = folder(root, role)
    totals = Counter()
    sessions = set()
    paths=list(directory.glob("*.json"))
    if role=="train":
        paths.extend((directory.parent/"train").glob("*.json"))
    for path in paths:
        if not ID.fullmatch(path.stem):
            continue
        entry = read(path)
        require(entry.get("role") == role, "Die Zuordnung der gespeicherten Runde ist unklar.")
        if entry.get("state") == "confirmed":
            totals.update(row["id"] for row in entry["cues"] if row["confirmed"])
            sessions.add(entry["capture_session"])
    return totals, sessions


def progress(root, role):
    totals, _ = summaries(root, role)
    ids = list(SETS.get(role,GESTURES))
    if role=="custom":
        file=folder(root,role)/"settings.json"
        cfg=read(file) if file.exists() else {}
        goals=cfg.get("goals",{})
        counts={k:totals[k]-cfg.get("base",{}).get(k,totals[k]) for k in ids}
        return dict(counts=counts,goals=goals,pause=cfg.get("pause",1100),completed=sum(counts.values()),
                    goal=sum(goals.values()),left=[k for k in ids if counts[k]<goals.get(k,0)],
                    daily_running=DAILY.get("role")==role and DAILY.get("running",False),daily_remaining=0,
                    daily_segments=totals[REST])
    level = min(totals[key] for key in ids)
    goal=100 if role=="train" else 5 if role=="blind67" else TARGET
    due=max(0,(level//20)*20-totals[REST])
    left=[REST] if due else [] if level>=goal else [key for key in ids if totals[key]==level]
    return dict(counts={key:totals[key] for key in [*ids,REST]},completed=level,goal=goal,
                daily_remaining=due, left=left, daily_running=DAILY.get("role")==role and DAILY.get("running",False))


def draft_view(doc):
    return dict(run=doc["run"], role=doc["role"], plan=doc["plan"],
                feedback={row["id"]:row["feedback"] for row in doc["cues"] if "feedback" in row},
                saved=[row["id"] for row in doc["cues"] if not row.get("invalid")],
                rejected={row["id"]:row["invalid"] for row in doc["cues"] if row.get("invalid")},
                state=doc["state"])


def snapshot(capture):
    with capture.lock:
        capture.refresh()
        require(capture.file_id and capture.frames and -25 <= now_ms() - capture.frames[-1][2] < 900,
                "Das Signal fehlt. Warte auf Live-EMG und drücke bei Bedarf die Bandtaste kurz.")
        return capture.file_id[0].name.removesuffix(".samples.jsonl"), list(capture.frames)


def status(root, role):
    with LOCK:
        path = folder(root, role) / "draft.json"
        report=path.with_name("score.json")
        score=read(report)["total"] if role=="blind67" and report.exists() else None
        return dict(role=role, score=score, gestures=list(SETS.get(role,GESTURES).values()), action_ms=LENGTH.get(role,ACTION_MS), negative_ms=NEGATIVE_MS,
                    draft=draft_view(read(path)) if path.exists() else None, **progress(root, role))


def begin(root, capture, role):
    with LOCK:
        require(not DAILY.get("running"),"Die Alltagsaufnahme läuft bereits.")
        directory = folder(root, role)
        other = "check" if role == "train" else "train"
        require(not (directory / "draft.json").exists(), "Es gibt eine offene Runde. Bitte lade die Seite neu.")
        for area in ("train","custom","check","blind67",*SETS):
            require(area==role or not (folder(root, area) / "draft.json").exists(), "Bitte schließe zuerst die offene Runde im anderen Bereich ab.")
        session, frames = snapshot(capture)
        excluded=(("train","custom","check",*SETS) if role=="blind67" else
                  ("train","custom","blind67",*SETS) if role=="check" else ("check","blind67"))
        require(all(session not in summaries(root, area)[1] for area in excluded),
                "Für Training und Prüfung brauchst du getrennte Bandsitzungen. Schließe alle Studio-Tabs, warte 30 Sekunden, lege das Band neu an und öffne das Studio erneut.")
        pr = progress(root, role)
        require(not pr["daily_remaining"],"Starte jetzt die Alltagsaufnahme.")
        require(pr["left"], "Alle Runden sind vollständig.")
        plan = [key for key in pr["left"] if key != REST]
        RANDOM.shuffle(plan)
        if REST in pr["left"]:
            plan.append(REST)
        identifier = uuid4().hex
        doc = dict(version=1, run=identifier, role=role, round_number=pr["completed"]+1, hand="right",
                   state="draft", started_ms=now_ms(), capture_session=session,
                   stream=identifier+".samples.jsonl", sample_hz=BAND_HZ, channels=8,
                   label_source="studio_prompt", plan=plan, cues=[], last_sequence=None,
                   events_reference=session+".events.jsonl", observed_gaps=0)
        directory.mkdir(parents=True, exist_ok=True)
        save(directory/"draft.json", doc)
        return draft_view(doc)


def active(directory, run):
    require(isinstance(run, str) and ID.fullmatch(run), "Ungültige Runde.")
    draft = directory/"draft.json"
    require(draft.exists(), "Es gibt keine offene Runde mehr. Bitte lade den Stand neu.")
    doc = read(draft)
    require(doc["run"] == run, "Eine andere Runde ist geöffnet. Bitte lade den Stand neu.")
    return doc


def journal(directory, doc, frames, end_seq):
    last = doc["last_sequence"]
    floor = doc["started_ms"] - 2000
    new = [f for f in frames if (f[0] > last if last is not None else f[2] >= floor) and f[0] <= end_seq]
    require(new and new[-1][0] == end_seq, "Dieses Zeitfenster wurde bereits gespeichert oder fehlt.")
    path = directory/doc["stream"]
    # Recover cleanly after an interrupted write. Only uncommitted bytes in this draft can be replaced.
    with path.open("r+b" if path.exists() else "x+b") as file:
        offset = doc.get("committed_bytes", 0)
        require(file.seek(0, 2) >= offset, "Der lokale Messdatenstrom ist unvollständig.")
        file.seek(offset)
        file.truncate()
        for seq, clock, host, samples in new:
            if last is not None and (seq != last + 1 or abs(clock-doc["last_band_us"]-FRAME_SAMPLES*PERIOD_US)>2500):
                doc["observed_gaps"] += 1
            row = dict(sequence=seq, band_timestamp_us=clock, host_received_unix_ms=host, samples=samples)
            file.write((json.dumps(row, separators=(",", ":"))+"\n").encode())
            last = seq
            doc["last_band_us"] = clock
        doc["committed_bytes"] = file.tell()
    doc["last_sequence"] = last


def record(root, capture, data):
    with LOCK:
        directory = folder(root, data.get("role"))
        doc = active(directory, data.get("run"))
        key = data.get("id")
        cue = integer(data.get("cue_ms"), 1, 8_000_000_000_000, "Zeitmarke fehlt.")
        existing = next((r for r in doc["cues"] if r["id"] == key), None)
        if existing and existing["cue_ms"] == cue:
            return draft_view(doc)
        idx = len(doc["cues"])
        require(idx < len(doc["plan"]) and doc["plan"][idx] == key, "Die Geste gehört nicht an diese Stelle der Runde.")
        negative = key == REST
        duration = NEGATIVE_MS if negative else LENGTH.get(doc["role"],ACTION_MS)
        start = cue if negative else cue - PRE_MS
        stop = cue + duration
        require(doc["started_ms"] <= start and stop <= now_ms() <= stop + 8000, "Das Zeitfenster passt nicht zur Runde. Bitte wiederholen.")
        require(not idx or start >= doc["cues"][-1]["end_ms"], "Messfenster überschneiden sich.")
        session, frames = snapshot(capture)
        require(session == doc["capture_session"], "Das Band wurde neu verbunden. Bestätige die bisherigen Gesten und starte den Rest neu.")
        size = (stop - start)*BAND_HZ//1000
        marks = data.get("marks", [])
        require(isinstance(marks, list) and len(marks) <= 2 and
                all(type(v) is int and start <= v <= stop for v in marks) and
                marks == sorted(marks) and (not negative or not marks), "Ungültige manuelle Zeitmarke.")
        user_markers = dict(source="operator_spacebar", onset_ms=marks[0],
                            offset_ms=marks[1] if len(marks) == 2 else None) if marks else None
        try:
            samples, timing = BandCapture.slice(frames, start, size, timing=True)
            quality = signal_quality(samples)
        except ValueError as error:
            # Keep continuous raw data for inspection. Never offer an invalid attempt for confirmation.
            journal(directory, doc, frames, frames[-1][0])
            doc["cues"].append(dict(id=key, target=None, kind="invalid", start_ms=start,
                                    cue_ms=cue, end_ms=stop, invalid=str(error), confirmed=False))
            save(directory/"draft.json", doc)
            return draft_view(doc)
        journal(directory, doc, frames, timing["last_sequence"])
        doc["cues"].append(dict(id=key, target=None if negative else key, kind="negative" if negative else "prompt",
                                start_ms=start, cue_ms=cue, end_ms=stop, samples=size, timing=timing,
                                signal_quality=quality, manual=user_markers, confirmed=False))
        if doc["role"] in SETS and not negative:
            rows=observe(capture.path/doc["events_reference"],cue,stop)
            native=[r for r in rows or [] if r["event"]["type"]=="gesture" and not r["event"].get("synthetic")]
            names={"index":"Zeigefinger","middle":"Mittelfinger","thumb":"Daumen"}
            actions={"up":"↑","down":"↓","left":"←","right":"→","press":"Kontakt","release":"gelöst",
                     "doubletap":"Doppeltipp","tap":"Tipp","buttonHold":"Halten","singleTap":"Tipp","doubleTap":"Doppeltipp",
                     "buttonUp":"↑","buttonDown":"↓","buttonLeft":"←","buttonRight":"→","buttonPress":"Kontakt",
                     "buttonRelease":"gelöst","buttonHoldRelease":"gelöst"}
            labels=[]
            for row in native:
                e=row["event"]
                action=actions.get(e.get("derived")) or actions.get(e.get("action"))
                if action:
                    name=names.get(e.get("finger"),"Band")+" "+action
                    if not labels or labels[-1]!=name: labels.append(name)
            feedback=" · ".join(labels) or ("Kein Fingerereignis" if rows else "Ereignisprotokoll fehlt")
            doc["cues"][-1].update(native_events=native,feedback=feedback,
                                  motion_frames=sum(r["event"]["type"]=="orientation" for r in rows or []))
        save(directory/"draft.json", doc)
        return draft_view(doc)


def finish(root, data):
    with LOCK:
        role = data.get("role")
        directory = folder(root, role)
        run = data.get("run")
        require(isinstance(run, str) and ID.fullmatch(run), "Ungültige Runde.")
        dest = directory/(run+".json")
        if dest.exists():
            return status(root, role)
        doc = active(directory, run)
        accept = data.get("accept")
        recorded = {c["id"] for c in doc["cues"] if not c.get("invalid")}
        automatic = data.get("automatic", False)
        require(type(automatic) is bool and (not automatic or
                (role in ("train","custom",*SETS) and len(doc["cues"]) == len(doc["plan"]) and recorded)),
                "Nur abgeschlossene Trainingsrunden können automatisch gespeichert werden.")
        require(isinstance(accept, list) and all(isinstance(k, str) and k in recorded for k in accept)
                and len(set(accept)) == len(accept), "Nur gespeicherte Gesten können bestätigt werden.")
        for row in doc["cues"]:
            row["confirmed"] = row["id"] in accept
        doc.update(state="confirmed" if accept else "discarded", confirmed_ms=now_ms(),
                   automatic=automatic, label_source=("studio_prompt_auto_accepted" if automatic else
                   "studio_prompt_user_confirmed") if accept else "unconfirmed")
        if accept:
            stream = directory/doc["stream"]
            require(stream.is_file() and stream.stat().st_size == doc["committed_bytes"], "Messdaten fehlen. Bitte Runde überprüfen.")
        save(directory/"draft.json", doc)
        (directory/"draft.json").replace(dest)
        return status(root, role)


DAILY={}

def everyday_block(root,capture,role,renew,minutes=None):
    with LOCK:
        directory=folder(root,role)
        require(not DAILY.get("running"),"Die Alltagsaufnahme läuft bereits.")
        require(all(not (folder(root,a)/"draft.json").exists() for a in ("train","custom","check","blind67",*SETS)),
                "Schließe zuerst die offene Gestenrunde ab.")
        pr=progress(root,role)
        custom_daily=role=="custom" and minutes is not None
        if custom_daily:
            require(type(minutes) is int and 1<=minutes<=120,"Wähle für den Alltag 1 bis 120 Minuten.")
            remaining=minutes*60_000//NEGATIVE_MS
        else:
            remaining=pr["daily_remaining"]
            require(remaining>0,"Die Alltagsaufnahme ist noch nicht fällig.")
        session,_=snapshot(capture)
        excluded=("train","custom","blind67",*SETS) if role=="check" else ("check","blind67")
        require(all(session not in summaries(root,a)[1] for a in excluded),"Bitte eine getrennte Bandsitzung verwenden.")
        directory.mkdir(parents=True,exist_ok=True)
        cancel=Event()
        start=now_ms()
        DAILY.update(role=role,running=True,error=None,stop=cancel,end=start+remaining*NEGATIVE_MS,total_ms=remaining*NEGATIVE_MS,saved=0)
        def worker():
            try:
                for i in range(remaining):
                    cue=start+i*NEGATIVE_MS
                    end=cue+NEGATIVE_MS
                    while now_ms()<end+400:
                        if cancel.wait(min(2,max(0,(end+400-now_ms())/1000))):return
                        if renew:renew()
                    current,frames=snapshot(capture)
                    require(current==session,"Band neu verbunden. Bitte den Rest fortsetzen.")
                    if cancel.is_set():return
                    size=NEGATIVE_MS*BAND_HZ//1000
                    samples,timing=BandCapture.slice(frames,cue,size,timing=True)
                    quality=signal_quality(samples)
                    key=uuid4().hex
                    row=dict(id=REST,target=None,kind="negative",start_ms=cue,cue_ms=cue,end_ms=end,
                             samples=size,timing=timing,signal_quality=quality,manual=None,confirmed=True)
                    doc=dict(version=1,run=key,role=role,round_number=(pr["daily_segments"] if custom_daily else pr["counts"][REST])+i+1,hand="right",
                             state="confirmed",started_ms=cue,capture_session=session,stream=key+".samples.jsonl",
                             sample_hz=BAND_HZ,channels=8,label_source="studio_everyday_block",automatic=True,
                             plan=[REST],cues=[row],last_sequence=None,events_reference=session+".events.jsonl",
                             observed_gaps=0,confirmed_ms=now_ms())
                    with LOCK:
                        journal(directory,doc,[f for f in frames if f[0]>=timing["first_sequence"]],timing["last_sequence"])
                        save(directory/(key+".json"),doc)
                        DAILY["saved"]+=1
            except Exception as exc:
                DAILY["error"]=str(exc) or "Alltagsaufnahme unterbrochen."
            finally:
                with LOCK: DAILY["running"]=False
        Thread(target=worker,daemon=True).start()
        return daily_status(role)

def daily_status(role):
    with LOCK:
        require(DAILY.get("role")==role,"Keine aktuelle Alltagsaufnahme.")
        return dict(running=DAILY["running"],saved=DAILY.get("saved",0),error=DAILY["error"],ms=max(0,DAILY["end"]-now_ms()),total_ms=DAILY.get("total_ms",300000))

def dispatch(route, root, capture, data, renew=None):
    data = obj(data)
    if route=="configure":
        with LOCK:
            require(data.get("role")=="custom","Nur für freies Training.")
            directory=folder(root,"custom")
            require(not (directory/"draft.json").exists(),"Zuerst die offene Aufnahme abschließen.")
            require(not DAILY.get("running"),"Die Alltagsaufnahme läuft bereits.")
            goals=data.get("goals")
            require(isinstance(goals,dict) and set(goals)<=set(GESTURES) and
                    all(type(v) is int and 0<=v<=200 for v in goals.values()) and sum(goals.values())>0,
                    "Wähle mindestens eine Geste mit 1 bis 200 Wiederholungen.")
            pause=integer(data.get("pause"),800,30000,"Pause zwischen 0,8 und 30 Sekunden wählen.")
            base=summaries(root,"custom")[0]
            directory.mkdir(parents=True,exist_ok=True)
            save(directory/"settings.json",dict(goals=goals,base={k:base[k] for k in GESTURES},pause=pause))
        return status(root,"custom")
    if route=="daily-start":
        return everyday_block(root,capture,data.get("role"),renew)
    if route=="custom-daily-start":
        return everyday_block(root,capture,"custom",renew,data.get("minutes"))
    if route in ("daily-stop","daily-status"):
        with LOCK:
            result=daily_status(data.get("role"))
            if route=="daily-stop": DAILY["stop"].set()
            return result
    if route == "begin":
        return begin(root, capture, data.get("role"))
    if route == "record":
        return record(root, capture, data)
    if route == "finish":
        return finish(root, data)
    raise LookupError
