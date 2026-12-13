"use strict";

(() => {
  const el = id => document.getElementById(id);
  const keys = ["index", "middle", "ring", "little", "rest"];
  const names = {index: "Zeigefinger", middle: "Mittelfinger", ring: "Ringfinger",
    little: "Kleinfinger", rest: "Ruhe"};
  const short = {index: "Zeige", middle: "Mittel", ring: "Ring", little: "Klein", rest: "Ruhe"};
  const modes = {train: "Training", validation: "Validierung", test: "Prüfrunde"};
  const tracks = {
    pulse: {wave: "triangle", roots: [45, 41, 48, 43], melody: [12, 19, 24, 19], swing: 0,
      kick: [0, 1, 2, 3], hats: [0.5], snare: [1, 3]},
    step: {wave: "sine", roots: [38, 38, 41, 36], melody: [15, 19, 22, 19], swing: .08,
      kick: [0, 1.5, 2.5], hats: [.25, .75], snare: [1, 3]},
    orbit: {wave: "sawtooth", roots: [43, 46, 41, 48], melody: [24, 27, 31, 34], swing: 0,
      kick: [0, 2], hats: [.5, .75], snare: [1, 3]},
  };
  const storageKey = "nelloz-beat-block-round-v2";
  const state = {audio: null, noise: null, run: null, status: null};
  const stages = {
    idle: "Band getrennt. Das Training verbindet es beim Start.",
    adapter: "Bluetooth-Adapter wird vorbereitet.",
    searching: "Band wird gesucht. Halte die Taste bis zum schnellen weißen Blinken.",
    connecting: "Band gefunden. Verbindung wird aufgebaut.",
    recording: "Band verbunden, aber gerade keine frischen Messdaten.",
    "not-found": "Band im Suchlauf nicht sichtbar. Halte beim nächsten Start die Taste bis zum schnellen weißen Blinken.",
    connection: "Das Band wurde gefunden, aber die Verbindung ging verloren. Starte die Runde erneut.",
    "adapter-error": "Die Aufnahmeumgebung ist nicht bereit. Versuche den Start erneut.",
  };
  let bandPolling = false;
  let bandTimer;
  const epoch = () => performance.timeOrigin;
  const emptyCounts = () => Object.fromEntries(keys.map(label => [label, 0]));
  const count = label => state.status?.counts?.[label] ?? 0;
  const quota = () => state.status?.goal || 80;
  const remainingLabel = () => keys.find(label => count(label) < quota());
  const cueTitle = label => label === "rest" ? "Ruhe" : "Daumen an " + names[label];
  const instruction = label => label === "rest" ? "Hand auf jedem Klick locker lassen." :
    "Bei jedem Klick kurz tippen und wieder lösen.";
  const ref = () => {
    try { return JSON.parse(localStorage.getItem(storageKey)); } catch { return null; }
  };
  const remember = record => {
    try {
      if (record) localStorage.setItem(storageKey, JSON.stringify(record));
      else localStorage.removeItem(storageKey);
    } catch { /* The active tab can still capture without browser storage. */ }
  };

  function node(tag, value) {
    const item = document.createElement(tag);
    item.textContent = value;
    return item;
  }

  function describe(message, error = false) {
    el("beat-feedback").textContent = message;
    el("beat-feedback").classList.toggle("error", error);
  }

  function depict(phase, title, next = "", pulse = false) {
    el("beat-cue").dataset.phase = phase;
    el("beat-cue").classList.toggle("is-beat", pulse);
    if (el("beat-current").textContent !== title) el("beat-current").textContent = title;
    if (el("beat-next").textContent !== next) el("beat-next").textContent = next;
  }

  async function get(route, payload) {
    const request = payload === undefined ? {} : {method: "POST",
      headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)};
    const response = await fetch("/api/" + route, {...request, signal: AbortSignal.timeout(route === "beat-phrase" ? 90000 : 12000)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Das Studio antwortet gerade nicht.");
    return result;
  }

  function updateControls() {
    const run = state.run;
    const status = state.status;
    el("beat-start").disabled = !!run || !status?.available;
    el("beat-start").textContent = ref() ? "Training fortsetzen" :
      status?.next_role === "validation" ? "Validierung starten" : "Beat-Training starten";
    el("beat-test").hidden = status?.model !== "validated" || !!ref();
    el("beat-test").disabled = !!run;
    el("beat-preview").disabled = !!run && run.kind !== "preview";
    el("beat-preview").textContent = run?.kind === "preview" ? "Vorschau beenden" : "Track anhören";
    el("beat-stop").hidden = !run || run.kind === "preview";
    el("beat-skip").hidden = !run?.cues || run.kind === "preview";
    for (const id of ["beat-track", "beat-tempo"]) el(id).disabled = !!run;
    el("beat-model").textContent = status?.model === "validated" ? "Tipp-Modell validiert" :
      status?.model === "provisional" ? "Echtes Tipp-Modell · vorläufig" : "Tipp-Modell wartet auf Daten";
    updateCounts();
  }

  function updateCounts() {
    el("beat-counts").replaceChildren(...keys.map(key => node("span", short[key] + " " + count(key) + "/" + quota())));
  }

  async function loadStatus() {
    try {
      const current = ref();
      const status = await get("beat-status" + (current ? "?round=" + encodeURIComponent(current.id) : ""));
      if (status.complete) remember(null);
      state.status = status;
      if (!status.available) describe("Diese Studio-Instanz hat keine Bandaufnahme eingerichtet.", true);
    } catch {
      describe("Das Beat-Training erreicht das Studio gerade nicht. Öffne den Bereich erneut.", true);
    }
    if (!state.run) showReady();
    updateControls();
  }

  function showBand(band) {
    const text = band.live ? "Band verbunden · sEMG-Daten kommen an." :
      stages[band.recorder_stage] || stages.idle;
    if (el("beat-band-status").textContent !== text) el("beat-band-status").textContent = text;
  }

  async function pollBand() {
    clearTimeout(bandTimer);
    if (bandPolling || document.hidden || el("beat").hidden) return;
    bandPolling = true;
    try {
      showBand(await get("semg-status"));
    } catch {
      el("beat-band-status").textContent = "Bandstatus gerade nicht erreichbar.";
    } finally {
      bandPolling = false;
      if (!document.hidden && !el("beat").hidden) bandTimer = setTimeout(pollBand, 1800);
    }
  }

  function unlockAudio() {
    // Chrome requires resume() in the click's user-activation task, before a network request.
    const Audio = globalThis.AudioContext || globalThis.webkitAudioContext;
    if (!Audio) return Promise.reject(new Error("Dieser Browser unterstützt keine Audioausgabe für den Beat."));
    try {
      state.audio ||= new Audio({latencyHint: "interactive"});
      let timeout;
      const resumed = state.audio.resume();
      const deadline = new Promise((_, reject) => {
        timeout = setTimeout(() => reject(new Error("Chrome hat die Tonausgabe nicht gestartet. Prüfe das Ausgabegerät und klicke erneut.")), 5000);
      });
      return Promise.race([resumed, deadline]).then(() => {
        if (state.audio.state !== "running") throw new Error("Audio ist pausiert. Klicke erneut auf Start und prüfe die Tonausgabe.");
      }).finally(() => clearTimeout(timeout));
    } catch (error) {
      return Promise.reject(error);
    }
  }

  function tone(bus, when, midi, duration, level, wave) {
    const ctx = state.audio;
    const oscillator = ctx.createOscillator(), envelope = ctx.createGain();
    oscillator.type = wave;
    oscillator.frequency.value = 440 * 2 ** ((midi - 69) / 12);
    envelope.gain.setValueAtTime(.0001, when);
    envelope.gain.exponentialRampToValueAtTime(level, when + .006);
    envelope.gain.exponentialRampToValueAtTime(.0001, when + duration);
    oscillator.connect(envelope).connect(bus);
    oscillator.start(when);
    oscillator.stop(when + duration + .01);
  }

  function drum(bus, when, kind) {
    const ctx = state.audio;
    if (kind === "kick") {
      const oscillator = ctx.createOscillator(), gain = ctx.createGain();
      oscillator.frequency.setValueAtTime(125, when);
      oscillator.frequency.exponentialRampToValueAtTime(41, when + .085);
      gain.gain.setValueAtTime(.24, when);
      gain.gain.exponentialRampToValueAtTime(.001, when + .15);
      oscillator.connect(gain).connect(bus);
      oscillator.start(when);
      oscillator.stop(when + .16);
      return;
    }
    if (!state.noise) {
      state.noise = ctx.createBuffer(1, Math.ceil(ctx.sampleRate * .19), ctx.sampleRate);
      const data = state.noise.getChannelData(0);
      for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
    }
    const sound = ctx.createBufferSource(), gain = ctx.createGain(), filter = ctx.createBiquadFilter();
    const snare = kind === "snare";
    sound.buffer = state.noise;
    filter.type = "highpass";
    filter.frequency.value = snare ? 1000 : 6800;
    gain.gain.setValueAtTime(snare ? .16 : .085, when);
    gain.gain.exponentialRampToValueAtTime(.001, when + (snare ? .14 : .045));
    sound.connect(filter).connect(gain).connect(bus);
    sound.start(when);
    sound.stop(when + (snare ? .15 : .05));
  }

  function scheduleTrack(run, start, count, period, countIn) {
    const ctx = state.audio, song = tracks[el("beat-track").value];
    run.bus = ctx.createGain();
    run.bus.gain.value = .58;
    run.bus.connect(ctx.destination);
    for (let i = 0; i < count; i++) {
      const when = start + i * period;
      const bar = Math.floor((i - countIn) / 4);
      const step = ((i - countIn) % 4 + 4) % 4;
      tone(run.bus, when, i < countIn ? 92 : 87, .046, .22, "sine");
      if (i < countIn) continue;
      const root = song.roots[bar % song.roots.length];
      if (step === 0 || step === 2) tone(run.bus, when, root + (step === 2 ? 7 : 0), period * .82, .15, "triangle");
      tone(run.bus, when + period * (.47 + song.swing), root + song.melody[step], period * .43,
        song.wave === "sawtooth" ? .039 : .075, song.wave);
      for (const hit of song.kick.filter(beat => Math.floor(beat) === step))
        drum(run.bus, when + (hit - step) * period, "kick");
      if (song.snare.includes(step)) drum(run.bus, when, "snare");
      for (const subdivision of song.hats) drum(run.bus, when + subdivision * period, "hat");
    }
  }

  function stopAudio(run) {
    cancelAnimationFrame(run.animation);
    if (run.bus) {
      run.bus.disconnect();
      run.bus = null;
    }
  }

  function audioClock() {
    const ctx = state.audio;
    const reading = ctx.getOutputTimestamp?.();
    if (reading?.contextTime > 0 && reading.performanceTime > 0) return reading;
    return {contextTime: ctx.currentTime - (ctx.outputLatency || ctx.baseLatency || 0),
      performanceTime: performance.now()};
  }

  function showReady() {
    const label = remainingLabel();
    if (!label) return;
    el("beat-phase").textContent = "Bereit · " + count(label) + " / " + quota() + " erfasst";
    depict("idle", cueTitle(label), instruction(label));
  }

  function stop(message, error = false) {
    const run = state.run;
    if (!run) return;
    state.run = null;
    stopAudio(run);
    showReady();
    if (message) describe(message, error);
    updateControls();
  }

  function phrase(run, preview = false, automatic = false) {
    stopAudio(run);
    el("beat-results").hidden = true;
    const period = 60 / Number(el("beat-tempo").value);
    const label = run.label;
    const remaining = preview ? 0 : quota() - count(label);
    const countIn = preview || automatic ? 0 : 4;
    const length = preview ? 16 : countIn + remaining;
    const start = state.audio.currentTime + (automatic ? 3 : .28);
    run.cues = Array.from({length: remaining}, () => ({label, skip: false}));
    run.last = -1;
    const capture = {block: crypto.randomUUID().replaceAll("-", ""), sent: 0, pending: Promise.resolve(), rows: []};
    const batchSize = state.status?.batch_size || 12;
    scheduleTrack(run, start, length, period, countIn);
    el("beat-phase").textContent = preview ? "Vorschau" : modes[run.record.role] + " · Einzählen";
    depict("lead", preview ? "Track-Vorschau" : cueTitle(label),
      preview ? "Ein Klick pro Schlag." : automatic ? instruction(label) : "Der Block beginnt nach vier Einzählklicks.");
    if (!preview) el("beat-announcement").textContent = cueTitle(label);
    updateControls();
    let displayed = -2;
    let firstClick;
    const render = () => {
      if (state.run !== run) return;
      if (document.hidden || state.audio.state !== "running") {
        stop("Der Abschnitt wurde pausiert. Mit Fortsetzen bekommst du einen neuen Einzähler.", true);
        return;
      }
      const clock = audioClock();
      const elapsed = clock.contextTime - start;
      const index = Math.floor(elapsed / period);
      if (elapsed < 0) {
        if (automatic) {
          const text = "Start in " + Math.ceil(-elapsed) + " s";
          if (el("beat-phase").textContent !== text) el("beat-phase").textContent = text;
        }
        run.animation = requestAnimationFrame(render);
        return;
      }
      if (elapsed >= length * period + .22) {
        if (preview) stop("Vorschau beendet.");
        else {
          firstClick ??= epoch() + clock.performanceTime + 1000 * (start + countIn * period - clock.contextTime);
          submitBatches(run, capture, remaining, firstClick, period, batchSize);
          settlePhrase(run, capture);
        }
        return;
      }
      if (!preview && firstClick !== undefined) {
        // Save elapsed clicks while the song keeps playing and raw samples are still buffered.
        const safe = Math.min(remaining, Math.floor((elapsed - .12) / period) - countIn);
        const sendThrough = safe - (safe - capture.sent) % batchSize;
        if (sendThrough - capture.sent >= batchSize)
          submitBatches(run, capture, sendThrough, firstClick, period, batchSize);
      }
      const active = elapsed - index * period < .09 && index < length;
      el("beat-cue").classList.toggle("is-beat", active);
      if (index !== displayed && index < length) {
        displayed = index;
        if (preview) el("beat-phase").textContent = "Vorschau · Schlag " + (index + 1);
        else if (index < countIn) el("beat-phase").textContent = "Einzählen · " + (index + 1) + " / " + countIn;
        else {
          const cueIndex = index - countIn;
          // Map the audio timeline onto the capture clock once. A repaint cannot change the spacing.
          firstClick ??= epoch() + clock.performanceTime + 1000 * (start + countIn * period - clock.contextTime);
          run.last = cueIndex;
          el("beat-phase").textContent = modes[run.record.role] + " · " + (cueIndex + 1) + " / " + remaining;
          depict(label === "rest" ? "rest" : "tap", cueTitle(label), instruction(label), active);
        }
      }
      run.animation = requestAnimationFrame(render);
    };
    run.animation = requestAnimationFrame(render);
  }

  function showResult(result, cues) {
    const target = el("beat-results");
    const totals = new Map();
    for (const cue of cues) totals.set(cue.status, (totals.get(cue.status) || 0) + 1);
    const rows = [...totals].map(([status, total]) => node("li", total + " × " + status));
    const list = node("ul", "");
    list.append(...rows);
    const summary = [];
    if (result.report) {
      const report = result.report;
      const accuracy = new Intl.NumberFormat("de-DE", {style: "percent", maximumFractionDigits: 0}).format(report.accuracy);
      summary.push(node("p", accuracy + " richtig · " + report.accepted + "/" + report.total + " erkannt"));
      const metrics = node("ul", "");
      metrics.append(...keys.map(k => node("li", names[k] + " · " + report.matrix[k][k] + "/" + report.per_class[k].support)));
      summary.push(metrics);
    }
    target.replaceChildren(...summary, node("p", "Letzter Abschnitt"), list);
    target.hidden = false;
  }

  function submitBatches(run, capture, end, firstClick, period, batchSize) {
    while (capture.sent < end) {
      const start = capture.sent;
      capture.sent = Math.min(end, start + batchSize);
      const cues = run.cues.slice(start, capture.sent).map((cue, i) =>
        ({...cue, ms: Math.round(firstClick + (start + i) * 1000 * period)}));
      const payload = {round: run.record.id, role: run.record.role, block: capture.block,
        phrase: crypto.randomUUID().replaceAll("-", ""), mode: "continuous-gesture",
        period_ms: Math.round(period * 1000), cues};
      capture.pending = capture.pending.then(() => saveBatch(run, capture, payload));
    }
  }

  async function saveBatch(run, capture, payload) {
    if (state.run !== run) return;
    try {
      let result;
      try {
        result = await get("beat-phrase", payload);
      } catch (error) {
        if (state.run !== run || !["TimeoutError", "TypeError"].includes(error.name)) throw error;
        result = await get("beat-phrase", payload);
      }
      if (state.run !== run) return;
      state.status = {...state.status, ...result};
      capture.rows.push(...result.cues);
      capture.result = result;
      updateCounts();
    } catch (error) {
      if (state.run === run) stop(error.message + " Der abgeschlossene Teil bleibt gespeichert. Klicke auf Fortsetzen.", true);
    }
  }

  async function settlePhrase(run, capture) {
    stopAudio(run);
    el("beat-phase").textContent = "Auswerten";
    depict("idle", cueTitle(run.label), "Hand lockern. Das Studio überprüft die Messfenster.");
    run.cues = null;
    updateControls();
    await capture.pending;
    if (state.run !== run) return;
    const result = capture.result;
    showResult(result, capture.rows);
    if (result.complete) {
      remember(null);
      stop(result.message || "Runde gespeichert.");
      el("beat-phase").textContent = "Abgeschlossen";
      depict("idle", "Runde abgeschlossen", "Das Studio hat alle fünf Klassen gespeichert.");
      updateControls();
      return;
    }
    const next = remainingLabel();
    const remaining = quota() - count(next);
    describe(next === run.label ? "Noch " + remaining + " für diese Geste. In drei Sekunden geht es weiter." :
      "Block gespeichert. Die nächste Geste beginnt in drei Sekunden.");
    run.label = next;
    phrase(run, false, true);
  }

  async function waitForBand(run) {
    let tried = false;
    const timeout = performance.now() + 115000;
    while (state.run === run && performance.now() < timeout) {
      const band = await get("semg-status");
      if (state.run !== run) return false;
      showBand(band);
      if (band.live) return true;
      if (!band.recorder && !tried) {
        await get("band-start", {});
        tried = true;
      } else if (band.recorder_error && !band.recorder) {
        throw new Error(stages[band.recorder_stage] || "Die Verbindung ist fehlgeschlagen. Starte erneut.");
      }
      depict("idle", band.recorder_stage === "connecting" ? "Band gefunden" : "Band verbinden",
        stages[band.recorder_stage] || "Halte die Bandtaste etwa drei Sekunden, bis die LED schnell weiß blinkt.");
      await new Promise(resolve => setTimeout(resolve, 1100));
    }
    if (state.run === run) throw new Error("Zeit für die Bandverbindung abgelaufen. Starte die Runde erneut.");
    return false;
  }

  async function start(kind) {
    if (state.run) {
      if (kind === "preview" && state.run.kind === "preview") stop("Vorschau beendet.");
      return;
    }
    const audio = unlockAudio();
    const run = {kind};
    state.run = run;
    updateControls();
    try {
      await audio;
      if (state.run !== run) return;
      if (kind === "preview") {
        phrase(run, true);
        return;
      }
      const stored = ref();
      state.status = await get("beat-status" + (stored ? "?round=" + encodeURIComponent(stored.id) : ""));
      if (state.run !== run) return;
      const previous = stored && !state.status.complete ? stored : null;
      run.record = previous ?? {id: crypto.randomUUID().replaceAll("-", ""),
        role: kind === "test" ? "test" : state.status.next_role};
      if (!previous) {
        state.status.counts = emptyCounts();
      }
      run.label = remainingLabel();
      remember(run.record);
      if (await waitForBand(run) && state.run === run) {
        describe("Bleibe bei der angezeigten Geste. Mit X lässt du einen verfehlten Tipp aus.");
        phrase(run);
      }
    } catch (error) {
      if (state.run === run) stop(error.message, true);
    }
  }

  function skip() {
    const run = state.run;
    if (!run?.cues?.[run.last]) return;
    run.cues[run.last].skip = true;
    describe(names[run.cues[run.last].label] + " übersprungen. Der Versuch wird nachgeholt.");
  }

  el("beat-preview").addEventListener("click", () => start("preview"));
  el("beat-start").addEventListener("click", () => start("train"));
  el("beat-test").addEventListener("click", () => start("test"));
  el("beat-stop").addEventListener("click", () => stop("Pausiert. Die erfassten Abschnitte bleiben gespeichert."));
  el("beat-skip").addEventListener("click", skip);
  document.addEventListener("keydown", event => {
    if (event.code === "KeyX" && state.run?.cues && !event.repeat) skip();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop("Die Ansicht wurde ausgeblendet. Klicke zum Fortsetzen.");
    else pollBand();
  });
  for (const button of document.querySelectorAll("[data-tab]")) {
    button.addEventListener("click", () => {
      if (button.dataset.tab === "beat") {
        if (!state.run) loadStatus();
        pollBand();
      } else stop("Pausiert. Die erfassten Abschnitte bleiben gespeichert.");
    });
  }
  if (new URLSearchParams(location.search).get("modus") === "beat") el("beat-tab").click();
})();
