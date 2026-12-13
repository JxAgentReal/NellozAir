"use strict";

const el = id => document.getElementById(id);
const gestures = {
  rest: ["Ruhe", "Rechte Hand locker lassen. Finger und Daumen berühren sich nicht."],
  index: ["Daumen an Zeigefinger", "Rechte Daumen- und Zeigefingerspitze leicht zusammenführen und ruhig halten."],
  middle: ["Daumen an Mittelfinger", "Rechte Daumen- und Mittelfingerspitze leicht zusammenführen und ruhig halten."],
  ring: ["Daumen an Ringfinger", "Rechte Daumen- und Ringfingerspitze leicht zusammenführen und ruhig halten."],
  little: ["Daumen an Kleinfinger", "Rechte Daumen- und Kleinfingerspitze leicht zusammenführen und ruhig halten."],
  uncertain: ["Unsicher"]
};
const labels = ["rest", "index", "middle", "ring", "little"];
const roles = {train: "Training", validation: "Validierung", test: "Test"};
const current = {sessions: [], model: null, guide: null, practice: null, plan: null,
  liveEnabled: false, bandLive: false, bandLauncher: false, bandRecording: false,
  bandError: false, bandSource: null, bandChecked: false, bluezStage: null, liveTest: null, pendingSession: null,
  autoTraining: null, tab: "train"};
let working = false;

function feedback(text = "", isError = false) {
  const node = el("feedback");
  node.hidden = !text;
  node.textContent = text;
  node.classList.toggle("error", isError);
}

const MAX_FILE_BYTES = 48 * 1024 * 1024;

async function request(route, record) {
  const body = JSON.stringify(record);
  if (new Blob([body]).size > MAX_FILE_BYTES)
    throw new Error("Die Daten für diese Aktion sind zusammen größer als 48 MiB. Weniger Sitzungen pro Training laden.");
  const response = await fetch("/api/" + route, {
    method: "POST", headers: {"Content-Type": "application/json"}, body
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Lokale Anfrage fehlgeschlagen.");
  return result;
}

function run(button, action) {
  el(button).addEventListener("click", async () => {
    if (working) return;
    working = true;
    update();
    try {
      feedback();
      await action();
    } catch (error) {
      feedback(error.message, true);
    } finally {
      working = false;
      update();
    }
  });
}

async function readJson(file) {
  if (!file) throw new Error("Eine JSON-Datei auswählen.");
  if (file.size > MAX_FILE_BYTES) throw new Error("Datei größer als 48 MiB.");
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const encoding = bytes[0] === 255 && bytes[1] === 254 ? "utf-16le"
      : bytes[0] === 254 && bytes[1] === 255 ? "utf-16be" : "utf-8";
    return JSON.parse(new TextDecoder(encoding, {fatal: true}).decode(bytes));
  } catch {
    throw new Error("Ungültiges JSON in " + file.name + ". UTF-8 oder UTF-16 mit BOM verwenden.");
  }
}

function download(filename, data) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function update() {
  const model = current.model;
  const synthetic = model?.profile.synthetic === true;
  el("model-status").textContent = model
    ? (synthetic ? "Demo-Modell aktiv · synthetische Daten" : model.provisional
      ? "Echtes Bandmodell aktiv · Validierung ausstehend" : "Modell aktiv · " + model.profile.source)
    : current.liveEnabled ? "Bereit für echtes Bandtraining" : "Kein Modell aktiv";
  el("model-status").classList.toggle("synthetic", synthetic);
  el("fit").disabled = working || current.sessions.filter(s => s.info.role === "train").length < 3
    || current.sessions.filter(s => s.info.role === "validation").length !== 1;
  el("clear-sessions").disabled = working || current.sessions.length === 0;
  el("save-model").disabled = working || !model;
  for (const id of ["sessions", "model-file", "demo"]) el(id).disabled = working;
  el("demo").hidden = current.liveEnabled;
  el("run-test").disabled = working || !model || synthetic ||
    (!el("test-file").files.length && !current.liveTest);
  el("run-practice").disabled = working || !model || synthetic || !el("window-file").files.length;
  el("test-file").disabled = working || !model || synthetic;
  el("window-file").disabled = working || !model || synthetic;
  for (const id of ["demo-test", "demo-practice"]) {
    el(id).hidden = !synthetic;
    el(id).disabled = working;
  }
  for (const option of Array.from(el("target").options || []))
    option.disabled = !!model && !Object.hasOwn(model.centers, option.value);
  if (model && !Object.hasOwn(model.centers, el("target").value)) el("target").value = "rest";
  updateSource();
}

function usesBand() {
  return current.liveEnabled && el("capture-source").value === "live";
}

function bluezStatusText(stage, handwriting = false) {
  const stages = {idle: "Runde starten, um das Band von Windows zu übernehmen.", adapter: "Bluetooth-Adapter wird vorbereitet.",
      searching: "Bluetooth-Suche bereit. Drück die Bandtaste kurz.",
    connecting: "Band gefunden. Verbindung wird aufgebaut.",
    recording: handwriting ? "Band verbunden. Warte auf Handschriftsignale." : "Band verbunden. Warte auf EMG-Signale.",
    "adapter-error": "Bluetooth-Adapter gerade nicht verfügbar. Das Studio versucht es erneut."};
  return stages[stage] || stages.idle;
}

function updateSource() {
  const live = current.liveEnabled;
  const automatic = current.autoTraining;
  const occupied = !!current.guide || !!automatic;
  el("capture-hint").hidden = usesBand();
  el("start").disabled = occupied || working || (usesBand() && !current.bandLive);
  el("auto-start").hidden = !!automatic;
  el("auto-start").disabled = occupied || working || !current.bandChecked ||
    (!current.bandLive && !current.bandLauncher);
  el("auto-start").textContent = current.model?.profile.synthetic === false && !current.model.provisional
    ? "Mit neuen Messungen trainieren" : "Live-Training starten";
  el("resume").disabled = !!current.guide?.live && !current.bandLive;
  el("capture-source").disabled = occupied || working;
  el("save-session").hidden = !current.pendingSession;
  el("save-session").disabled = working;
  el("stop").hidden = !occupied;
  el("stop").disabled = working;
  el("band-status").hidden = !live;
  const reconnect = !current.bandRecording && !current.bandLive && occupied;
  el("band-controls").hidden = !live || !current.bandLauncher || (!reconnect && (occupied || !current.bandRecording));
  el("band-start").hidden = !reconnect;
  el("band-stop").hidden = occupied;
  el("band-start").disabled = working || current.bandRecording;
  el("band-stop").disabled = working || !current.bandRecording;
  if (live) {
    const text = current.bandLive ? "Meta Neural Band verbunden · 8 Kanäle bei 2.048 Hz"
      : current.bluezStage ? bluezStatusText(current.bluezStage)
      : current.bandRecording ? "Verbindung wird aufgebaut. Taste am Band 3 Sekunden halten, bis die LED schnell weiß blinkt."
      : current.bandError ? "Aufnahme beendet. Band erneut verbinden, um die Sitzung fortzusetzen."
      : "Band bereit für die Verbindung.";
    if (el("band-status").textContent !== text) el("band-status").textContent = text;
  }
}

function selectModel(model) {
  current.model = model;
  for (const id of ["validation-report", "test-report", "practice-result"]) el(id).hidden = true;
  el("test-file").value = "";
  el("window-file").value = "";
}

function drawSessions() {
  const items = current.sessions.map(s => {
    const row = document.createElement("li");
    const name = s.info.id + " · " + roles[s.info.role] + " · " +
      labels.filter(label => label in s.info.counts).map(label => s.info.counts[label]).join("/") + " Versuche";
    const text = cell("span", name);
    const remove = cell("button", "Entfernen");
    remove.type = "button";
    remove.setAttribute("aria-label", "Sitzung " + s.info.id + " entfernen");
    remove.addEventListener("click", () => {
      if (working) return;
      current.sessions = current.sessions.filter(entry => entry !== s);
      drawSessions();
      update();
    });
    row.append(text, remove);
    return row;
  });
  el("session-list").replaceChildren(...items);
}

el("sessions").addEventListener("change", async () => {
  if (working) return;
  working = true;
  update();
  try {
    feedback();
    const next = [];
    for (const file of el("sessions").files) {
      const data = await readJson(file);
      const info = await request("session", {session: data});
      if (info.role === "test" || info.profile.synthetic)
        throw new Error("Hier nur echte Trainings- und Validierungssitzungen importieren. Tests gehören in den Testtab.");
      if ([...current.sessions, ...next].some(s => s.info.id === info.id))
        throw new Error("Sitzung " + info.id + " wurde bereits importiert.");
      const imported = [...current.sessions, ...next];
      if (imported.length >= 16) throw new Error("Höchstens 16 Sitzungen pro Training.");
      if (info.role === "validation" && imported.some(s => s.info.role === "validation"))
        throw new Error("Eine Validierung ist bereits geladen. Entferne sie zuerst, um sie zu ersetzen.");
      const previous = imported[0]?.info.profile;
      if (previous && JSON.stringify(previous) !== JSON.stringify(info.profile))
        throw new Error("Sitzung " + info.id + " hat ein anderes Messprofil.");
      next.push({data, info});
    }
    current.sessions.push(...next);
    drawSessions();
  } catch (error) {
    feedback(error.message, true);
  } finally {
    el("sessions").value = "";
    working = false;
    update();
  }
});

el("clear-sessions").addEventListener("click", () => {
  current.sessions = [];
  drawSessions();
  update();
});
el("model-file").addEventListener("change", async () => {
  if (!el("model-file").files.length || working) return;
  working = true;
  update();
  try {
    const raw = await readJson(el("model-file").files[0]);
    const result = await request("model", {model: raw});
    if (current.liveEnabled && result.model.profile.synthetic)
      throw new Error("Für das Bandtraining ein Modell mit echten Messdaten wählen.");
    selectModel(result.model);
    feedback("Modell geladen.");
  } catch (error) {
    feedback(error.message, true);
  } finally {
    el("model-file").value = "";
    working = false;
    update();
  }
});
el("save-model").addEventListener("click", () => {
  download(current.model.profile.synthetic ? "nelloz-modell-demo.json" : "nelloz-modell.json", current.model);
});

function cell(tag, value, className = "") {
  const node = document.createElement(tag);
  node.textContent = value;
  if (className) node.className = className;
  return node;
}
function table(headers, rows) {
  const wrapper = document.createElement("div");
  wrapper.className = "table-wrap";
  const node = document.createElement("table");
  const header = node.createTHead().insertRow();
  header.append(...headers.map(text => cell("th", text)));
  const body = node.createTBody();
  for (const [name, values, mark] of rows) {
    const row = body.insertRow();
    const title = cell("th", name);
    title.scope = "row";
    row.append(title, ...values.map((value, i) => cell("td", value, i === mark ? "correct" : "")));
  }
  wrapper.append(node);
  return wrapper;
}
const percent = value => value === null ? "–" : new Intl.NumberFormat("de", {
  style: "percent", maximumFractionDigits: 1
}).format(value);

function showReport(id, title, report) {
  const target = el(id);
  const activeLabels = labels.filter(label => label in report.matrix);
  const classes = [...activeLabels, "uncertain"];
  target.replaceChildren(
    cell("h2", title),
    cell("p", current.model.profile.synthetic ? "Synthetische Demo · zufällig erzeugte Signale" :
      "Messprofil · " + current.model.profile.source),
    cell("p", "Richtig " + percent(report.accuracy) + " · Klassenmittel " + percent(report.balanced_accuracy) +
      " · Abdeckung " + report.accepted + "/" + report.total + " · Fehlaktivierung in Ruhe " +
      percent(report.rest_false_activation)),
    cell("h3", "Konfusionsmatrix"),
    table(["Soll / erkannt", ...classes.map(k => gestures[k][0])], activeLabels.map((actual, i) =>
      [gestures[actual][0], classes.map(predicted => report.matrix[actual][predicted]), i])),
    cell("h3", "Pro Klasse"),
    table(["Geste", "Versuche", "Trefferquote", "Präzision"], activeLabels.map(label => {
      const row = report.per_class[label];
      return [gestures[label][0], [row.support, percent(row.recall), percent(row.precision)]];
    })),
    cell("p", "Unsichere Antworten zählen als fehlende Treffer. Die Präzision bezieht sich auf abgegebene Klassenentscheidungen.", "subtle")
  );
  target.hidden = false;
}

async function fitModel(route, sessions = current.sessions) {
  const result = await request(route, {
    sessions: route === "train" ? sessions.map(s => s.data) : [],
    all_fingers: true,
  });
  selectModel(result.model);
  showReport("validation-report", "Validierung", result.validation);
  feedback(route === "demo" ? "Demo-Modell geladen. Test und Übung sind jetzt verfügbar." : "Dein sEMG-Modell ist aktiv.");
}
for (const [id, route] of [["fit", "train"], ["demo", "demo"]]) {
  run(id, () => fitModel(route));
}
for (const [id, demo] of [["run-test", false], ["demo-test", true]]) {
  run(id, async () => {
    el("test-report").hidden = true;
    const testFile = el("test-file").files[0];
    const session = demo ? null : testFile ? await readJson(testFile) : current.liveTest;
    const result = await request("test", {model: current.model, session, demo});
    showReport("test-report", "Test · " + result.session_id, result.report);
    feedback("Test abgeschlossen.");
  });
}
for (const [id, demo] of [["run-practice", false], ["demo-practice", true]]) {
  run(id, async () => {
    const box = el("practice-result");
    box.hidden = true;
    const target = el("target").value;
    const window = demo ? null : await readJson(el("window-file").files[0]);
    const result = await request("practice", {model: current.model, target, window, demo});
    box.textContent = (demo ? "Synthetisch · " : "") + "Ziel: " + gestures[target][0] +
      " · Ergebnis: " + gestures[result.label][0] + " · " + result.reason;
    box.hidden = false;
    box.classList.toggle("synthetic", demo);
  });
}

function shuffle(sequence) {
  for (let i = sequence.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [sequence[i], sequence[j]] = [sequence[j], sequence[i]];
  }
  return sequence;
}

function phase(state, seconds, render, complete) {
  const deadline = performance.now() + seconds * 1000;
  function tick() {
    const remaining = Math.ceil((deadline - performance.now()) / 1000);
    if (remaining <= 0) return complete();
    render(remaining);
    state.timer = setTimeout(tick, Math.max(20, deadline - performance.now() - (remaining - 1) * 1000));
  }
  tick();
}

function guideCue(title, text, phaseName, count = "–") {
  el("guide-title").textContent = title;
  el("guide-text").textContent = text;
  el("guide-step").textContent = phaseName;
  el("guide-count").textContent = count;
  const announcement = phaseName + ". " + title;
  if (el("guide-announcement").textContent !== announcement)
    el("guide-announcement").textContent = announcement;
}

function guideControls(running, paused = false) {
  el("start").disabled = running;
  el("role").disabled = running;
  el("reps").disabled = running;
  el("resume").hidden = !paused;
  el("retry").hidden = true;
  el("plan").disabled = !current.plan;
  updateSource();
}
function stopGuide(message) {
  if (current.guide) clearTimeout(current.guide.timer);
  if (current.autoTraining) clearTimeout(current.autoTraining.timer);
  current.guide = null;
  current.autoTraining = null;
  guideControls(false);
  updateAutoProgress();
  guideCue("Sitzung abgebrochen", message, "Bereit");
}

function pauseGuide(message) {
  const guide = current.guide;
  if (!guide || guide.paused) return;
  clearTimeout(guide.timer);
  guide.paused = true;
  guide.attempt = null;
  guideControls(true, true);
  guideCue("Aufnahme pausiert", message, guide.trials.length + " gültige Versuche");
}

function bandTrainingSessions(profile = current.bandSource) {
  return current.sessions.filter(entry => entry.info.role === "train" && entry.info.profile.source === profile &&
    labels.every(label => Object.hasOwn(entry.info.counts, label)))
    .sort((a, b) => b.info.id.localeCompare(a.info.id));
}

function updateAutoProgress() {
  const completed = Math.min(3, bandTrainingSessions().length);
  const text = current.model?.profile.source === current.bandSource && current.model && !current.model.provisional
    ? "Persönliches Modell geladen."
    : completed + " von 3 Trainingsblöcken abgeschlossen. Danach folgt die Validierung und das Modell wird automatisch gespeichert.";
  if (el("auto-progress").textContent !== text) el("auto-progress").textContent = text;
}

async function saveRecordedSession() {
  const session = current.pendingSession;
  if (!session) return;
  const info = await request("save-session", {session});
  current.pendingSession = null;
  const {active_model: activeModel, ...sessionInfo} = info;
  if (activeModel) selectModel(activeModel);
  if (info.role === "test") {
    current.liveTest = session;
    feedback("Testsitzung gespeichert. Unter Test kannst du sie auswerten.");
  } else {
    if (!current.sessions.some(entry => entry.info.id === info.id))
      current.sessions.push({data: session, info: sessionInfo});
    drawSessions();
    updateAutoProgress();
    if (current.autoTraining) {
      const flow = current.autoTraining;
      if (info.role === "train") {
        flow.trainingLeft--;
        phase(flow, 12, t => guideCue("Kurze Pause",
          "Lockere die Hand und ändere die Armhaltung leicht. Danach geht es automatisch weiter.", "Block abgeschlossen", t),
          nextAutoSession);
      } else {
        guideCue("Modell wird trainiert", "Die Validierung prüft alle fünf Klassen.", "Validierung abgeschlossen");
        await fitModel("train", [...bandTrainingSessions(info.profile.source).slice(0, 3), {data: session, info}]);
        current.autoTraining = null;
        updateAutoProgress();
        feedback("Dein persönliches Modell wurde automatisch gespeichert und aktiviert.");
        guideCue("Training abgeschlossen", "Das Studio lädt dein Modell bei jedem Start.", "Fertig");
      }
      return;
    }
    feedback("Sitzung lokal gespeichert.");
    const compatible = current.sessions.filter(entry =>
      JSON.stringify(entry.info.profile) === JSON.stringify(info.profile) &&
      labels.every(label => Object.hasOwn(entry.info.counts, label)))
      .sort((a, b) => b.info.id.localeCompare(a.info.id));
    const training = compatible.filter(entry => entry.info.role === "train").slice(0, 3);
    const validation = compatible.find(entry => entry.info.role === "validation");
    if (training.length === 3 && validation) {
      await fitModel("train", [...training, validation]);
    }
  }
}

run("save-session", async () => {
  try {
    await saveRecordedSession();
  } catch (error) {
    if (current.autoTraining) {
      current.autoTraining = null;
      guideCue("Training unterbrochen", "Mit Live-Training starten kannst du fortfahren.", "Bereit");
    }
    throw error;
  }
});

function nextTrial(guide) {
  guide.paused = false;
  const index = guide.trials.length;
  if (index === guide.sequence.length) {
    current.plan = {format: "nelloz-plan-v1", session_id: guide.id, role: guide.role,
      trials: guide.trials.map(({trial_id, label, window_start_ms}) => ({trial_id, label, window_start_ms}))};
    current.guide = null;
    guideControls(false);
    if (guide.live) {
      current.pendingSession = {v: 1, session_id: guide.id, role: guide.role,
        profile: guide.profile, trials: guide.trials.map(({trial_id, label, start_ms, samples}) =>
          ({trial_id, label, start_ms, samples}))};
      guideCue("Aufnahme abgeschlossen", "Die beschriftete Sitzung wird lokal gespeichert.", "Fertig");
      el("save-session").click();
      return;
    }
    guideCue("Plan vollständig", "Rohdatenexport stoppen. Aufnahmeplan speichern und mit dem Rohdatenexport zusammenführen.", "Fertig");
    return;
  }
  const label = guide.sequence[index];
  if (guide.live && !current.bandLive) {
    pauseGuide("Die Bandverbindung fehlt. Stelle sie wieder her und wähle Weiter.");
    return;
  }
  const [name, instruction] = gestures[label];
  const title = "Versuch " + (index + 1) + "/" + guide.sequence.length;
  const attempt = {};
  guide.attempt = attempt;
  phase(guide, 3, t => guideCue(name, "Rechte Hand bis zum Start locker lassen.", title + " · Bereit machen", t), () => {
    const start = Date.now();
    phase(guide, 2, t => guideCue(name, instruction, title + " · Jetzt", t), () => {
      const trial = {trial_id: "v" + (index + 1), label, window_start_ms: start + 650};
      let note = "Geste verfehlt? Jetzt „Versuch wiederholen“ wählen.";
      function recordNote(text) {
        note = text;
        if (current.guide === guide && guide.attempt === attempt && !guide.retry)
          el("guide-text").textContent = text;
      }
      const measurement = guide.live ? request("semg-window", {start_ms: trial.window_start_ms})
        .then(window => {
          recordNote("Messfenster erfasst. Bei verfehlter Geste „Versuch wiederholen“ wählen.");
          return {window};
        }, error => {
          recordNote(error.message + " Der Versuch wird wiederholt.");
          return {error};
        }) : null;
      el("retry").hidden = false;
      phase(guide, 3, t => guideCue("Loslassen und entspannen",
        guide.retry ? "Dieser Versuch wird wiederholt." : note, title + " · Erholung", t), async () => {
        const measured = measurement ? await measurement : null;
        if (current.guide !== guide || guide.attempt !== attempt) return;
        el("retry").hidden = true;
        if (measured?.error) {
          guide.retry = false;
          pauseGuide(measured.error.message + " Weiter wiederholt diesen Versuch.");
          return;
        }
        if (measured) {
          guide.profile = measured.window.profile;
          trial.samples = measured.window.samples;
          trial.start_ms = measured.window.start_ms;
        }
        if (!guide.retry) guide.trials.push(trial);
        const repeated = guide.retry;
        guide.retry = false;
        if (repeated || guide.trials.length === guide.sequence.length || guide.trials.length % (2 * labels.length) !== 0) {
          nextTrial(guide);
        } else if (current.autoTraining) {
          phase(guide, 6, t => guideCue("Hand lockern", "Der nächste Abschnitt startet gleich.", title + " · Pause", t),
            () => nextTrial(guide));
        } else {
          pauseGuide("Lockere die Hand. Wenn du bereit bist, wähle Weiter.");
        }
      });
    });
  });
}

function startGuide(role, reps, live) {
  if (current.pendingSession) {
    feedback("Die letzte Sitzung konnte nicht gespeichert werden. Versuche es erneut.", true);
    return;
  }
  const id = "rechts-" + new Date().toISOString().replace(/[:.]/g, "-") + "-" +
    crypto.randomUUID().slice(0, 8);
  current.plan = null;
  current.guide = {id, role,
    sequence: Array.from({length: Math.ceil(reps / 2)}, (_, i) =>
      shuffle(i * 2 + 1 < reps ? [...labels, ...labels] : [...labels])).flat(),
    trials: [], paused: false, retry: false, live};
  el("session-id").hidden = !!current.autoTraining;
  el("session-id").textContent = id + " · " + roles[role];
  guideControls(true);
  nextTrial(current.guide);
}
el("start").addEventListener("click", () => {
  startGuide(el("role").value, Number(el("reps").value), usesBand());
});

function nextAutoSession() {
  const flow = current.autoTraining;
  if (!flow) return;
  flow.waiting = !current.bandLive || document.hidden || current.tab !== "train";
  if (flow.waiting) {
    guideCue("Training wartet", "Sobald das Band verbunden und die Ansicht geöffnet ist, geht es weiter.", "Bereit");
    return;
  }
  if (current.pendingSession) {
    el("save-session").click();
    return;
  }
  const remaining = flow.trainingLeft;
  startGuide(remaining > 0 ? "train" : "validation", 6, true);
}

async function connectBand() {
  const result = await request("band-start", {});
  current.bandRecording = result.recorder;
  current.bandError = false;
}

run("auto-start", async () => {
  if (current.guide || current.autoTraining) return;
  const existing = bandTrainingSessions().length;
  const validated = current.model?.profile.synthetic === false && !current.model.provisional;
  current.autoTraining = {trainingLeft: Math.max(3 - existing, validated ? 1 : 0)};
  try {
    if (!current.bandLive && !current.bandRecording) await connectBand();
    if (current.pendingSession) await saveRecordedSession();
    else nextAutoSession();
  } catch (error) {
    current.autoTraining = null;
    throw error;
  }
});

el("resume").addEventListener("click", () => {
  if (!current.guide || (current.guide.live && !current.bandLive)) return;
  guideControls(true);
  current.guide.retry = false;
  nextTrial(current.guide);
});
el("retry").addEventListener("click", () => {
  if (!current.guide || el("retry").hidden) return;
  current.guide.retry = true;
  el("retry").hidden = true;
  el("guide-text").textContent = "Dieser Versuch wird wiederholt.";
});
el("stop").addEventListener("click", () => stopGuide("Neue Sitzung beginnen, wenn du wieder bereit bist."));
el("plan").addEventListener("click", () => download(current.plan.session_id + "-plan.json", current.plan));
el("capture-source").addEventListener("change", () => {
  updateSource();
});
run("band-start", connectBand);
run("band-stop", async () => {
  await request("band-stop", {});
  if (current.guide?.live) pauseGuide("Bandaufnahme gestoppt. Bei neuer Verbindung kannst du fortsetzen.");
});

function stopPractice() {
  if (current.practice) clearTimeout(current.practice.timer);
  current.practice = null;
  el("target").disabled = false;
  el("practice-start").disabled = false;
  el("practice-stop").hidden = true;
  el("practice-count").textContent = "–";
}
el("practice-start").addEventListener("click", () => {
  const practice = {};
  current.practice = practice;
  el("practice-result").hidden = true;
  el("target").disabled = true;
  el("practice-start").disabled = true;
  el("practice-stop").hidden = false;
  const target = el("target").value;
  const [name, instruction] = gestures[target];
  el("practice-title").textContent = name;
  const render = (name, text, count) => {
    el("practice-phase").textContent = name;
    if (el("practice-text").textContent !== text) el("practice-text").textContent = text;
    el("practice-count").textContent = count;
  };
  phase(current.practice, 3, t => render("Bereit machen", "Rechte Hand locker lassen.", t), () => {
    const start = Date.now();
    phase(current.practice, 2, t => render("Jetzt", instruction, t), () => {
      const bandModel = current.bandLive && current.model?.profile.source === current.bandSource;
      const activeModel = current.model;
      const measurement = bandModel ? request("semg-window", {start_ms: start + 650})
        .then(window => request("practice", {model: activeModel, target, window}))
        .then(result => ({result}), error => ({error})) : null;
      phase(current.practice, 2, t => render("Erholung", "Loslassen. Finger locker lassen.", t), async () => {
        const measured = measurement ? await measurement : null;
        if (current.practice !== practice) return;
        stopPractice();
        if (measured) {
          render("Fertig", measured.error?.message || "Messfenster ausgewertet.", "–");
          if (measured.result) {
            const box = el("practice-result");
            box.textContent = "Ziel: " + name + " · Ergebnis: " + gestures[measured.result.label][0] +
              " · " + measured.result.reason;
            box.classList.toggle("synthetic", false);
            box.hidden = false;
          }
        } else {
          render("Fertig", "Fensterstart für die lokale CSV: " + (start + 650) + " ms Unix-Zeit.", "–");
        }
      });
    });
  });
});
el("practice-stop").addEventListener("click", () => {
  stopPractice();
  el("practice-phase").textContent = "Abgebrochen";
  el("practice-text").textContent = "";
});

for (const button of document.querySelectorAll("[data-tab]")) {
  button.addEventListener("click", () => {
    const name = button.dataset.tab;
    current.tab = name;
    for (const tab of document.querySelectorAll("[data-tab]")) {
      tab.setAttribute("aria-pressed", String(tab === button));
      el(tab.dataset.tab).hidden = tab !== button;
    }
    if (name !== "train") pauseGuide("Zur Aufnahme zurückkehren und Weiter wählen. Ein laufender Versuch wird wiederholt.");
    if (name !== "practice" && current.practice) el("practice-stop").click();
  });
}
if (globalThis.location && new URLSearchParams(location.search).get("modus") === "beat") {
  el("beat-tab").click();
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    pauseGuide("Das Browserfenster war ausgeblendet. Weiter wiederholt den unterbrochenen Versuch.");
    if (current.practice) el("practice-stop").click();
  }
});
el("test-file").addEventListener("change", () => {
  el("test-report").hidden = true;
  feedback();
  update();
});
for (const id of ["window-file", "target"]) el(id).addEventListener("change", () => {
  el("practice-result").hidden = true;
  feedback();
  update();
});
update();
let studioPresenceActive = false;
async function renewStudioPresence() {
  if (!studioPresenceActive || document.hidden) return;
  try { await request("studio-capture-start", {}); }
  catch { /* The band status reports connection failures. */ }
}
document.addEventListener("visibilitychange", renewStudioPresence);
async function monitorBand() {
  const recorderWasRunning = current.bandRecording;
  try {
    const response = await fetch("/api/semg-status");
    const status = response.ok ? await response.json() : {};
    current.bandLive = status.live === true;
    current.bandSource = status.profile?.source;
    current.bandRecording = status.recorder === true;
    current.bandError = status.recorder_error === true;
    current.bandChecked = !!status.profile;
    current.bluezStage = status.bluez ? status.recorder_stage : null;
  } catch {
    current.bandLive = false;
  }
  if (current.autoTraining && current.bandLauncher && recorderWasRunning &&
      !current.bandRecording && !current.bandError) {
    try {
      await connectBand();
    } catch (error) {
      feedback(error.message, true);
    }
  }
  if (current.autoTraining?.waiting) nextAutoSession();
  updateAutoProgress();
  updateSource();
  setTimeout(monitorBand, 1500);
}
fetch("/api/startup").then(async response => {
  const startup = await response.json();
  if (!response.ok) throw new Error(startup.error || "Das Studio konnte nicht geladen werden.");
  return startup;
}).then(startup => {
  current.liveEnabled = startup.live_capture === true;
  current.bandLauncher = startup.band_launcher === true;
  studioPresenceActive = startup.fastpath_capture === true;
  if (studioPresenceActive) {
    if (new URLSearchParams(location.search).get("modus")!=="gesten") request("studio-capture-start",{claim:true}).catch(()=>{});
    renewStudioPresence();
    setInterval(renewStudioPresence, 3000);
  }
  el("auto-training").hidden = !current.liveEnabled;
  el("manual-training").open = !current.liveEnabled;
  el("capture-source-row").hidden = !current.liveEnabled;
  if (current.liveEnabled) monitorBand();
  if (startup.sessions?.length && !current.sessions.length) {
    current.sessions = startup.sessions;
    drawSessions();
  }
  if (startup.live_test) current.liveTest = startup.live_test;
  if (startup.model && (!current.liveEnabled || !startup.model.profile.synthetic) && !current.model && !working) {
    selectModel(startup.model);
    if (startup.validation) showReport("validation-report", "Demo-Validierung", startup.validation);
  }
  update();
}).catch(error => feedback(error.message, true));
