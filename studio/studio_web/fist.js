"use strict";
(() => {
  const el = id => document.getElementById(id);
  const start = el("fist-start"), stop = el("fist-stop"), mode = el("fist-mode");
  const phase = el("fist-phase"), cue = el("fist-cue"), result = el("fist-result");
  const alphabet = el("writing-letters");
  const handGesture = el("hand-gesture");
  const handSteps = el("hand-steps"), review = el("hand-review");
  let catalog;
  const names = {rest:"Hand locker lassen",fist:"Faust schließen und halten",open:"Hand aktiv öffnen und halten",
    relax:"Hand einfach entspannen",move:"Zeiger bewegen",click:"Klickgeste ausführen",scroll:"Scrollgeste ausführen",
    write:"Schreibbewegung machen",reach:"Nach einem Gegenstand greifen"};
  const instructions = {
    beat:"40 BPM. Auf den Klick bewegen, bis zum nächsten Klick halten.",
    transition:"Schließe und öffne abwechselnd zügig und langsam. Halte die Endposition kurz.",
    negative:"Führe die angezeigte Alltagsbewegung aus. Faust und Öffnen sollen dabei nicht auslösen.",
    test:"Lege das Band für eine getrennte Prüfung neu an. Führe die gemischten Aufgaben aus.",
    "writing-train":"Schreibe jeweils nur den gezeigten Kleinbuchstaben. Trainiere am Tisch oder in der Luft.",
    "writing-check":"Schreibe die Buchstaben erneut. Dieser Block bewertet das Profil.",
    "hand-train":"Bewege dich erst beim Ton. Führe die gewählte Geste einmal aus, lockere danach die Hand.",
    "hand-check":"Lege das Band neu an. Führe die Geste beim Ton in deiner normalen Handhaltung aus."
  };
  let active;
  const writing = () => mode.value.startsWith("writing");
  const syncMode = () => {
    el("fist-instruction").textContent = instructions[mode.value];
    el("writing-targets").hidden = !writing();
    el("hand-targets").hidden = !mode.value.startsWith("hand-");
    const steps = catalog?.gestures.find(item => item.id === handGesture.value)?.steps || [];
    handSteps.hidden = el("hand-targets").hidden || !steps.length;
    handSteps.textContent = steps.join(" → ");
  };
  mode.onchange = () => { syncMode(); refresh(); };
  syncMode();
  async function request(route, signal, data) {
    const response = await fetch("/api/" + route, {signal, ...(data === undefined ? {} : {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)
    })});
    const body = await response.json();
    if (!response.ok) throw new Error(body.error);
    return body;
  }
  const loadCatalog = async () => {
    if (catalog) return catalog;
    const loaded = await request("hand-catalog");
    const groups = new Map();
    for (const gesture of loaded.gestures) {
      if (!groups.has(gesture.group)) {
        const group = document.createElement("optgroup");
        group.label = gesture.group;
        groups.set(gesture.group, group);
      }
      groups.get(gesture.group).append(new Option(gesture.title, gesture.id));
    }
    handGesture.replaceChildren(...groups.values());
    catalog = loaded;
    syncMode();
    return catalog;
  };
  handGesture.onchange = syncMode;
  loadCatalog().catch(() => { /* Starting a hand round retries the request. */ });

  function confirmAttempt(signal) {
    return new Promise(resolve => {
      const finish = value => {
        review.hidden = true;
        el("hand-accept").onclick = el("hand-repeat").onclick = null;
        signal.removeEventListener("abort", cancel);
        resolve(value);
      };
      const cancel = () => finish(false);
      if (signal.aborted) { cancel(); return; }
      review.hidden = false;
      el("hand-accept").onclick = () => finish(true);
      el("hand-repeat").onclick = cancel;
      signal.addEventListener("abort", cancel, {once:true});
    });
  }
  async function refresh() {
    try {
      const status = await request(writing() ? "writing-status" : "semg-status");
      el("fist-live").textContent = status.live ? "Live-Bandsignal verfügbar." : status.bluez ?
        bluezStatusText(status.recorder_stage, writing()) :
        writing() ? "Warte auf FastPath-Studioaufnahme mit Handschriftsignalen." :
                    "Warte auf EMG-Signale.";
    } catch { el("fist-live").textContent = "Aufnahmestatus nicht erreichbar."; }
  }
  refresh();
  setInterval(() => { if (!document.getElementById("beat").hidden) refresh(); }, 1800);
  const sleep = ms => new Promise(resolve => setTimeout(resolve, Math.max(0,ms)));
  stop.onclick = () => active?.abort();
  function taskList(kind, letters) {
    if (kind.startsWith("writing")) {
      const selected = [...new Set(letters.toLowerCase().replace(/[^a-z]/g,""))];
      if (selected.length < 4 || selected.length > 13) throw new Error("Wähle 4 bis 13 verschiedene Buchstaben.");
      return Array.from({length:4}, (_, block) => selected.map((label, index) =>
        ({label:selected[(index+block)%selected.length], block, period:2600, offset:220}))).flat();
    }
    const ordered = kind==="negative" ? ["relax","move","click","scroll","write","reach"] :
      kind==="test" ? ["rest","fist","open","move","fist","open","click","scroll","reach"] :
      Array.from({length:3}, () => ["rest","fist","open"]).flat();
    return Array.from({length:4}, (_, block) => ordered.map((label,index) => ({
      label, block, period:kind==="transition"?1900:1500, offset:kind==="transition"?820:450,
      speed:kind==="transition" && label!=="rest" ? (block+Math.floor(index/3))%2?"langsam":"zügig" : null
    }))).flat();
  }
  start.onclick = async () => {
    const control = active = new AbortController();
    const kind = mode.value, speech = writing();
    const extended = kind.startsWith("hand-");
    let audio;
    let lastFailure = "";
    start.disabled = mode.disabled = alphabet.disabled = true;
    handGesture.disabled = true;
    stop.disabled = false;
    result.textContent = "";
    phase.textContent = "Bandsignal prüfen";
    try {
      try {
        audio = new (window.AudioContext || window.webkitAudioContext)();
        audio.resume().catch(() => {});
      } catch {}
      const loaded = extended ? await loadCatalog() : null;
      const statusRoute = speech ? "writing-status" : "semg-status";
      let ready = await request(statusRoute, control.signal);
      if (!ready.live && ready.bluez) {
        await request("studio-capture-start", control.signal, {claim:true});
        const until = performance.now() + 78000;
        phase.textContent = "Warte auf Bandsignal";
        while (!ready.live && performance.now() < until && !control.signal.aborted) {
          cue.textContent = bluezStatusText(ready.recorder_stage, speech);
          await sleep(900);
          ready = await request(statusRoute, control.signal);
        }
      }
      if (!ready.live) throw new Error(speech ? "Die FastPath-Studioaufnahme liefert keine Handschriftsignale." :
                                                "Die Aufnahme liefert gerade keine EMG-Daten.");
      const tasks = extended ? [] : taskList(kind, alphabet.value);
      function beep(label) {
        if (audio?.state !== "running") return;
        const osc = audio.createOscillator(), gain = audio.createGain(), now = audio.currentTime;
        osc.frequency.value = label==="fist"?880:label==="open"?690:550;
        osc.connect(gain).connect(audio.destination);
        gain.gain.setValueAtTime(.12, now);
        gain.gain.exponentialRampToValueAtTime(.001, now+.085);
        osc.start(now);
        osc.stop(now+.09);
      }
      for (let i=1;i<=4;i++) {
        if (control.signal.aborted) return;
        phase.textContent = `Einzählen ${i}/4`;
        cue.textContent = "Bereit machen";
        beep();
        await sleep(1500);
      }
      if (extended) {
        const role = kind === "hand-check" ? "check" : "train";
        const round = crypto.randomUUID();
        const gesture = handGesture.value;
        const specification = loaded.gestures.find(item => item.id === gesture);
        if (!specification) throw new Error("Wähle zuerst eine Handgeste.");
        let saved = 0;
        while (saved < 12) {
          const i = saved + 1;
          if (control.signal.aborted) return;
          if (document.hidden) throw new Error("Training unterbrochen. Lass den Tab während der Aufnahme sichtbar.");
          cue.textContent = "Hand locker lassen";
          phase.textContent = `Versuch ${i}/12 · Bereit`;
          await sleep(650);
          if (control.signal.aborted) return;
          cue.textContent = specification.title;
          phase.textContent = `Versuch ${i}/12`;
          const cue_ms = Date.now();
          beep("fist");
          await sleep(specification.window_ms - loaded.pre_ms + 300);
          if (control.signal.aborted) return;
          if (document.hidden) throw new Error("Training unterbrochen. Lass den Tab während der Aufnahme sichtbar.");
          try {
            const draft = await request("hand-attempt", control.signal, {role, gesture, round, cue_ms});
            phase.textContent = `Versuch ${i}/12 · Prüfen`;
            const confirmed = await confirmAttempt(control.signal);
            await request("hand-decision", undefined, {attempt:draft.attempt, confirm:confirmed});
            if (confirmed) saved++;
            result.textContent = confirmed ? `${saved}/12 bestätigte Versuche gespeichert.` :
              "Versuch verworfen. Dieselbe Geste kommt noch einmal.";
          } catch (error) {
            result.textContent = `${saved}/12 bestätigt. ${error.message}`;
          }
        }
        phase.textContent = "Abgeschlossen";
        return;
      }
      const trials = [];
      for (const [index, task] of tasks.entries()) {
        if (control.signal.aborted) return;
        if (document.hidden) throw new Error("Training unterbrochen. Lass den Tab während der Aufnahme sichtbar.");
        const {label, block, period, offset, speed} = task;
        phase.textContent = `Block ${block+1}/4 · Versuch ${index+1}/${tasks.length}`;
        cue.textContent = speech ? label : (names[label] + (speed ? " · " + speed : ""));
        const wall = Date.now(), launched = performance.now();
        beep(label);
        if (speech) {
          trials.push({label, start:wall+offset, end:wall+period-340});
          await sleep(period);
        } else {
          await sleep(offset+660);
          try {
            const frame = await request("fist-window", control.signal, {ms:wall+offset});
            trials.push({label, block, ms:wall+offset, samples:frame.samples});
          } catch (error) { lastFailure = error.message; }
          result.textContent = `${trials.length}/${index+1} gültige Fenster` + (lastFailure ? " · " + lastFailure : "");
          await sleep(period-(performance.now()-launched));
        }
      }
      if (!control.signal.aborted) {
        phase.textContent = "Auswerten";
        const saved = await request(speech?"writing-save":"fist-save", control.signal,
          speech ? {role:kind==="writing-check"?"check":"train",trials} : {mode:kind,trials});
        result.textContent = saved.message;
        if (saved.profile) {
          const link = document.createElement("a");
          link.href = "/api/training-profile?name=" + encodeURIComponent(saved.profile);
          link.download = saved.profile;
          link.textContent = "Profil herunterladen";
          result.append(" · ", link);
        }
        phase.textContent = "Abgeschlossen";
      }
    } catch (error) {
      if (!control.signal.aborted) {
        result.textContent = error.message;
        phase.textContent = "Training angehalten";
      }
    } finally {
      if (audio) audio.close().catch(() => {});
      if (control.signal.aborted) { phase.textContent = "Abgebrochen"; result.textContent = ""; }
      active = null;
      start.disabled = mode.disabled = alphabet.disabled = false;
      handGesture.disabled = false;
      stop.disabled = true;
    }
  };
})();
