"use strict";

(() => {
  const {$, api, bandLabel, connectBand, element, sentence, showNotice, wait} = window.FlowUI;
  const remote = location.hostname !== "127.0.0.1";
  const tokenKey = "nelloz-flow-handset";
  const state = {band: {live: false}, ready: false, token: null, task: null, connecting: false};
  const notice = (message, error) => showNotice($("morse-notice"), message, error);
  const condition = message => { $("morse-condition").textContent = message; };
  const display = text => text.replaceAll(".", "•").replaceAll("-", "−");
  const finger = symbol => ({".": "• Zeigefinger", "-": "− Mittelfinger", missed: "Kein Kontakt erkannt"})[symbol] ||
    "Kontakt unklar";
  const request = (name, data) => api("morse-" + name, data, state.token);

  function settings() {
    const [language, material] = $("morse-material").value.split("-");
    return {language, material, scheme: $("morse-scheme").value};
  }

  function controls() {
    const ready = state.band.live && !state.task && !state.connecting;
    $("morse-band-status").textContent = bandLabel(state.band);
    $("morse-band-status").dataset.live = String(state.band.live);
    $("morse-band").disabled = !!state.task || state.band.live || state.connecting || (remote && !state.token);
    $("morse-band").textContent = state.band.live ? "Band verbunden" : "Band verbinden";
    $("morse-learn").disabled = !ready;
    $("morse-learn").textContent = state.ready ? "Finger neu einlernen" : "Finger einlernen";
    $("morse-verify").disabled = !ready || !state.ready;
    $("morse-practise").disabled = !ready || !state.ready;
    $("morse-practise").textContent = settings().material === "alphabet" ? "Buchstaben üben" : "Üben";
    $("morse-write").disabled = !ready || !state.ready;
    $("morse-scheme").disabled = $("morse-material").disabled = !!state.task;
    $("morse-stop").hidden = !state.task;
    $("morse-missed").hidden = state.task?.purpose !== "verify";
  }

  async function check() {
    const status = await request("status", {});
    state.band = status.band;
    state.ready = status.ready;
    controls();
  }

  function setSchemeNote() {
    $("morse-scheme-note").textContent = settings().scheme === "fast"
      ? "Jeder Buchstabe hat eine eigene Folge. Der Code erkennt ihr Ende automatisch."
      : "Jedes Wort wird mit den internationalen Morsezeichen buchstabiert.";
  }

  async function showAlphabet() {
    if (!$("morse-reference").open) return;
    const scheme = settings().scheme;
    try {
      const {groups} = await request("alphabet", {scheme});
      if (settings().scheme !== scheme) return;
      $("morse-alphabet").replaceChildren(...groups.map(group => {
        const tile = element("div");
        tile.append(element("dt", group.label), element("dd", display(group.code)));
        return tile;
      }));
    } catch (error) {
      notice(error.message, true);
    }
  }

  function showGroups(task) {
    const groups = $("morse-groups");
    let position = 0;
    groups.replaceChildren(...task.target.groups.map(group => {
      const box = element("div");
      box.className = "morse-group";
      const code = element("b");
      code.setAttribute("aria-label", group.code);
      for (const mark of group.code) {
        const char = element("span", display(mark));
        if (position < task.progress) char.dataset.done = "";
        else if (position === task.progress) char.dataset.next = "";
        code.append(char);
        position++;
      }
      if (position <= task.progress) box.dataset.complete = "";
      box.append(element("small", group.label), code);
      return box;
    }));
    groups.hidden = false;
  }

  function showTarget(task, target) {
    task.target = target;
    task.progress = 0;
    task.expected = target.groups.map(group => group.code).join("");
    const currentSentence = $("morse-sentence");
    sentence(target, currentSentence);
    currentSentence.hidden = target.words.length < 2;
    $("morse-word").textContent = task.settings.material === "alphabet" ? target.exercise.toUpperCase() : target.exercise;
    const source = $("morse-source");
    source.hidden = !target.source;
    if (target.source) {
      source.href = "https://tatoeba.org/en/sentences/show/" + encodeURIComponent(target.source.id);
      source.textContent = ["Tatoeba", target.source.author].filter(Boolean).join(" · ");
    }
    showGroups(task);
  }

  async function practise(task, events) {
    for (const symbol of events) {
      if (!task.started && (symbol === "." || symbol === "-")) task.started = performance.now();
      if (symbol === "uncertain") {
        $("morse-feedback").textContent = "Kontakt unklar. Lass locker und wiederhole das Zeichen.";
        continue;
      }
      const expected = task.expected[task.progress];
      if (symbol !== expected) {
        $("morse-feedback").textContent = "Erkannt " + display(symbol) + " · erwartet " + display(expected) + ".";
        continue;
      }
      task.progress++;
      showGroups(task);
      $("morse-feedback").textContent = "Erkannt " + display(symbol);
      if (task.progress === task.expected.length) {
        task.completed++;
        const elapsed = (performance.now() - task.started) / 60000;
        const unit = task.settings.material === "alphabet" ? "Buchstaben" : "Wörter";
        const rate = task.completed >= 3 && elapsed > 0 ? " · " + (task.completed/elapsed).toFixed(1) + " " + unit + "/min" : "";
        $("morse-feedback").textContent = task.completed + " richtig" + rate;
        const next = await request("next", {...task.settings, id: task.target.session, position: task.target.position});
        if (state.task === task) showTarget(task, next);
        break;
      }
    }
  }

  async function stop(detail) {
    const task = state.task;
    state.task = null;
    controls();
    if (detail) condition(detail);
    if (task?.id) {
      try { await request("stop", {id: task.id}); } catch {}
    }
  }

  async function start(purpose) {
    if (state.task) return;
    const task = {purpose, settings: settings(), progress: 0, completed: 0};
    state.task = task;
    controls();
    notice("");
    $("morse-feedback").textContent = "";
    $("morse-contact").hidden = true;
    $("morse-missed").disabled = true;
    $("morse-source").hidden = $("morse-sentence").hidden = $("morse-groups").hidden = true;
    $("morse-output").hidden = purpose !== "free";
    if (purpose === "free") $("morse-text").value = "";
    $("morse-word").textContent = "Hand locker lassen";
    condition("Ruhe messen · zwei Sekunden");
    try {
      if (purpose === "practice") task.target = await request("task", task.settings);
      await wait(1800);
      if (state.task !== task) return;
      task.id = (await request("start", {
        ...task.settings, learn: purpose === "learn", free: purpose === "free", verify: purpose === "verify"
      })).id;
      if (state.task !== task) {
        await request("stop", {id: task.id});
        return;
      }
      if (purpose === "practice") showTarget(task, task.target);
      if (purpose === "free") $("morse-word").textContent = " ";
      while (state.task === task) {
        const missed = task.missed;
        task.missed = undefined;
        const result = await request("live", {id: task.id, missed});
        if (state.task !== task) break;
        if (result.latest && purpose !== "verify") {
          const contact = $("morse-contact");
          contact.textContent = "Zuletzt erkannt · " + finger(result.latest);
          contact.hidden = false;
        }
        if (purpose === "learn") {
          if (result.check) {
            const total = 2 * result.repetitions;
            const points = (result.check.matches["."] || 0) + (result.check.matches["-"] || 0);
            state.ready = result.check.accepted || state.ready;
            $("morse-word").textContent = points + " von " + total;
            await stop(result.check.accepted ? "Gesten gespeichert. Üben ist bereit." :
              "Die Kontakte waren zu ähnlich. Hand kurz entspannen und erneut einlernen.");
            return;
          }
          $("morse-word").textContent = finger(result.cue);
          const action = result.settle ? "Hand kurz lockern" : result.pressed ? "Finger lösen" :
            "Daumen kurz anlegen, dann lösen";
          condition(result.cue_count + " von " + result.repetitions + " · " + action);
        } else if (purpose === "verify") {
          const attempts = result.verification;
          task.attempts = attempts.length;
          $("morse-missed").disabled = result.settle || result.pressed || !result.verify_cue ||
            task.missed === task.attempts;
          const last = attempts.at(-1);
          if (last) {
            const contact = $("morse-contact");
            contact.textContent = "Versuch " + attempts.length + " · " + finger(last.detected) +
              (last.detected === last.expected ? " · richtig" : " · erwartet " + finger(last.expected));
            contact.hidden = false;
          }
          if (!result.verify_cue) {
            $("morse-word").textContent = "Ergebnis";
            $("morse-feedback").textContent = [".", "-"].map(symbol => {
              const trials = attempts.filter(attempt => attempt.expected === symbol);
              return finger(symbol) + " " + trials.filter(attempt => attempt.detected === symbol).length +
                "/" + trials.length;
            }).join(" · ");
            await stop("Fingerprüfung abgeschlossen.");
            return;
          }
          $("morse-word").textContent = finger(result.verify_cue);
          const action = result.settle ? "Kurz warten" : result.pressed ? "Finger lösen" : "Jetzt kurz berühren";
          condition("Versuch " + (attempts.length + 1) + "/" + result.verify_total + " · " + action);
        } else {
          if (result.interrupted) {
            task.interruptedUntil = performance.now() + 1800;
          }
          if (performance.now() < (task.interruptedUntil || 0)) {
            condition(purpose === "free" ? "Signal kurz unterbrochen. Aktuellen Buchstaben neu beginnen." :
              "Signal kurz unterbrochen. Weiter beim markierten Zeichen.");
          } else {
            condition(result.pressed ? "Kontakt erkannt · Finger lösen" : "Bereit für das nächste Zeichen");
          }
          if (purpose === "practice") {
            await practise(task, result.events);
          } else {
            $("morse-word").textContent = display(result.pending || "") || " ";
            $("morse-text").value = result.text || "";
            if (result.events.length) {
              const unclear = result.events.at(-1) === "uncertain";
              $("morse-feedback").textContent = unclear ? "Kontakt unklar. Aktuellen Buchstaben neu beginnen." : "";
            }
            if (!$("morse-feedback").textContent) {
              $("morse-feedback").textContent = result.spelling ? "Kurze Pause pro Buchstabe, längere Pause pro Wort." :
                "Leerzeichen " + display(result.space_code || "");
            }
          }
        }
        await wait(125);
      }
    } catch (error) {
      if (state.task === task) {
        await stop("Morse-Eingabe pausiert.");
        notice(error.message, true);
        try { await check(); } catch {}
      }
    }
  }

  $("morse-band").addEventListener("click", async () => {
    if (state.connecting) return;
    state.connecting = true;
    controls();
    notice("Halte die Bandtaste bei der Suche etwa drei Sekunden, bis die LED schnell weiß blinkt.");
    try {
      await connectBand(state.token, band => { state.band = band; controls(); }, () => state.connecting);
      if (state.band.live) notice("");
    } catch (error) {
      notice(error.message, true);
    } finally {
      state.connecting = false;
      controls();
    }
  });
  $("morse-learn").addEventListener("click", () => start("learn"));
  $("morse-verify").addEventListener("click", () => start("verify"));
  $("morse-missed").addEventListener("click", () => {
    if (state.task?.purpose !== "verify") return;
    state.task.missed = state.task.attempts;
    $("morse-missed").disabled = true;
  });
  $("morse-practise").addEventListener("click", () => start("practice"));
  $("morse-write").addEventListener("click", () => start("free"));
  $("morse-stop").addEventListener("click", () => stop("Morse-Eingabe pausiert."));
  $("morse-scheme").addEventListener("change", () => { setSchemeNote(); showAlphabet(); });
  $("morse-material").addEventListener("change", controls);
  $("morse-reference").addEventListener("toggle", showAlphabet);

  async function boot() {
    try {
      if (remote) {
        const key = location.hash.slice(1);
        if (key) {
          const paired = await api("pair", {key});
          localStorage.setItem(tokenKey, paired.token);
          history.replaceState(null, "", "/");
        }
        state.token = localStorage.getItem(tokenKey);
        if (!state.token) throw new Error("Scanne den Handy-Code im Wischstudio auf dem PC.");
      }
      await check();
      condition(state.ready ? "Punkt und Strich sind eingelernt." : "Zum Start die Finger einlernen.");
      setInterval(async () => {
        if (document.hidden || state.task || state.connecting) return;
        try { await check(); } catch {}
      }, 2400);
    } catch (error) {
      controls();
      notice(error.message, true);
    }
  }
  boot();
})();
