"use strict";

(() => {
  const {$, api, bandLabel, bindSuggestions, connectBand, element, id, sentence, showNotice, synchronize, trainingCue, wait} = window.FlowUI;
  const tokenKey = "nelloz-flow-handset";
  const rows = ["qwertzuiopü", "asdfghjklöä", "yxcvbnmß"];
  const state = {token: null, target: null, clock: null, band: {live: false},
    input: null, pointer: null, saving: false, connecting: false};
  const keys = $("phone-keys");
  const canvas = $("phone-trace");
  const alert = (message, error) => showNotice($("phone-alert"), message, error);
  const writer = bindSuggestions($("phone-text"), $("phone-suggestions"), () => state.token);
  let taskVersion = 0, clockJob = null;
  for (const row of rows) {
    const strip = element("div");
    strip.className = "key-row";
    for (const letter of row) {
      const key = element("span", letter.toUpperCase());
      key.dataset.key = letter;
      strip.append(key);
    }
    keys.append(strip);
  }

  function draw() {
    const context = canvas.getContext("2d");
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!context || !width || !height) return;
    const ratio = Math.min(3, devicePixelRatio || 1);
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
    }
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, width, height);
    const points = state.input?.points;
    if (!points?.length || state.target?.mode === "type") return;
    context.beginPath();
    context.moveTo(points[0][0] * width, points[0][1] * height);
    for (const [x, y] of points.slice(1)) context.lineTo(x * width, y * height);
    context.strokeStyle = "#237058";
    context.lineWidth = 5;
    context.lineCap = "round";
    context.lineJoin = "round";
    context.stroke();
  }

  function updateControls() {
    const ready = !!state.target && !!state.clock && state.band.live && !state.saving;
    keys.dataset.ready = String(ready);
    $("phone-mode").disabled = $("phone-role").disabled = state.saving;
    $("phone-band").hidden = state.band.live;
    $("phone-band").disabled = state.connecting;
    $("phone-band").textContent = state.connecting ? "Band wird verbunden …" : "Band verbinden";
    $("phone-clear").disabled = state.saving;
    $("phone-write-toggle").disabled = state.saving;
  }

  function setBand(band) {
    state.band = band;
    $("phone-status").dataset.live = String(band.live);
    $("phone-status").textContent = bandLabel(band);
    updateControls();
  }

  function showTarget(target) {
    state.target = target;
    $("phone-progress").textContent = "Runde " + target.round + " · Satz " + target.line + "/" + target.lines +
      " · " + target.recorded + " erfasst";
    sentence(target, $("phone-sentence"));
    const source = $("phone-source");
    source.hidden = !target.source;
    if (target.source) {
      source.href = "https://tatoeba.org/en/sentences/show/" + encodeURIComponent(target.source.id);
      source.textContent = ["Tatoeba", target.source.author].filter(Boolean).join(" · ");
    }
    trainingCue($("phone-word"), target);
    $("phone-note").textContent = target.anchor
      ? (target.mode === "type" ? "H antippen, dann das Kürzel" : "Auf H beginnen, dann das Kürzel wischen") +
        (target.spelling !== target.word ? " · „" + target.word + "“" : ".")
      : target.spelling !== target.word
      ? "Kürzel für „" + target.word + "“ " + (target.mode === "type" ? "tippen." : "wischen.") :
      target.mode === "type" ? "Tippe das markierte Wort." :
        "Wische durch die Buchstaben und hebe am Wortende ab.";
    for (const key of keys.querySelectorAll("[data-key]")) {
      key.toggleAttribute("data-first", key.dataset.key === (target.anchor || target.spelling[0]));
      key.toggleAttribute("data-anchor", key.dataset.key === target.anchor);
      key.toggleAttribute("data-required", target.spelling.includes(key.dataset.key));
    }
    updateControls();
  }

  function clearInput() {
    const pointer = state.pointer;
    state.pointer = null;
    state.input = null;
    if (pointer !== null && keys.hasPointerCapture(pointer)) keys.releasePointerCapture(pointer);
    draw();
  }

  async function loadTarget() {
    const version = ++taskVersion;
    clearInput();
    state.target = null;
    updateControls();
    try {
      const target = await api("session", {mode: $("phone-mode").value, role: $("phone-role").value}, state.token);
      if (version === taskVersion) showTarget(target);
    } catch (error) {
      alert(error.message, true);
    }
  }

  async function resync() {
    if (!clockJob) {
      clockJob = synchronize(state.token).then(value => {
        state.clock = value;
        updateControls();
      }).finally(() => { clockJob = null; });
    }
    return clockJob;
  }

  function eventTime(event) {
    const time = event.timeStamp, now = performance.now();
    return time > 0 && Math.abs(now - time) < 2000 ? time : now;
  }

  function point(event, key = null, force = false) {
    const input = state.input, rect = keys.getBoundingClientRect();
    const x = Math.min(1, Math.max(0, (event.clientX - rect.x) / rect.width));
    const y = Math.min(1, Math.max(0, (event.clientY - rect.y) / rect.height));
    const last = input.points.at(-1), time = Math.max(last?.[2] || 0, eventTime(event) - input.start);
    if (!force && last && time - last[2] < 16 && Math.hypot(x - last[0], y - last[1]) < .02) return;
    if (input.points.length >= 350) input.points = input.points.filter((_, i) => i % 2 === 0);
    input.points.push([x, y, time, key]);
  }

  keys.addEventListener("pointerdown", event => {
    if (keys.dataset.ready !== "true" || state.pointer !== null) return;
    const key = event.target.closest("[data-key]")?.dataset.key;
    if (!key) return;
    event.preventDefault();
    if (!state.input) {
      if (state.target.anchor && key !== state.target.anchor) {
        alert("Beginne jede Eingabe auf H.", true);
        return;
      }
      state.input = {start: eventTime(event), clock: state.clock, points: [], letters: ""};
      alert("");
    }
    const input = state.input;
    const spelling = (state.target.anchor || "") + state.target.spelling;
    if (state.target.mode === "type" && !spelling.startsWith(input.letters + key)) {
      clearInput();
      alert("Tippe zuerst H und danach das angezeigte Kürzel.", true);
      showTarget(state.target);
      return;
    }
    state.pointer = event.pointerId;
    keys.setPointerCapture(event.pointerId);
    point(event, state.target.mode === "type" || !input.points.length ? key : null, true);
    if (state.target.mode === "type") {
      input.letters += key;
      const typed = input.letters.slice(state.target.anchor ? 1 : 0);
      trainingCue($("phone-word"), state.target, typed);
    }
    draw();
  });

  keys.addEventListener("pointermove", event => {
    if (event.pointerId !== state.pointer || state.target?.mode === "type") return;
    const coalesced = event.getCoalescedEvents?.() || [];
    for (const sample of coalesced.length ? coalesced : [event]) point(sample);
    draw();
  });

  keys.addEventListener("pointerup", event => {
    if (event.pointerId !== state.pointer) return;
    point(event, null, true);
    state.pointer = null;
    if (keys.hasPointerCapture(event.pointerId)) keys.releasePointerCapture(event.pointerId);
    if (state.target.mode !== "type" ||
        state.input.letters === (state.target.anchor || "") + state.target.spelling) save(eventTime(event));
  });
  keys.addEventListener("pointercancel", event => {
    if (event.pointerId !== state.pointer) return;
    clearInput();
    if (state.target) showTarget(state.target);
    alert("Eingabe unterbrochen. Versuche das Wort erneut.", true);
  });
  new ResizeObserver(draw).observe(keys);

  async function save(end) {
    if (state.saving || !state.input) return;
    const input = state.input, target = state.target;
    state.saving = true;
    updateControls();
    $("phone-note").textContent = "sEMG-Messfenster wird geprüft …";
    try {
      if (end - input.start > 9500) throw new Error("Das Wort war zu lang. Beginne es noch einmal.");
      const payload = {session: target.session, take: id(), position: target.position,
        start_ms: input.start + input.clock.offset, end_ms: end + input.clock.offset,
        clock_error: input.clock.error, trace: input.points};
      await wait(180);
      let result;
      try { result = await api("record", payload, state.token); }
      catch (error) {
        if (error.status) throw error;
        result = await api("record", payload, state.token);
      }
      showTarget(result.target);
      alert("„" + target.word + "“ gespeichert.");
    } catch (error) {
      showTarget(target);
      alert(error.message, true);
    } finally {
      clearInput();
      state.saving = false;
      updateControls();
    }
  }

  $("phone-clear").addEventListener("click", () => {
    clearInput();
    if (state.target) showTarget(state.target);
    alert("");
  });
  $("phone-mode").addEventListener("change", loadTarget);
  $("phone-role").addEventListener("change", loadTarget);
  $("phone-band").addEventListener("click", async () => {
    if (state.connecting) return;
    state.connecting = true;
    alert("Halte die Bandtaste bei der Suche etwa drei Sekunden, bis die LED schnell weiß blinkt.");
    updateControls();
    try {
      await connectBand(state.token, setBand, () => state.connecting);
      if (state.band.live) alert("");
    } catch (error) {
      alert(error.message, true);
    } finally {
      state.connecting = false;
      updateControls();
    }
  });
  $("phone-write-toggle").addEventListener("click", () => {
    clearInput();
    $("phone-training").hidden = true;
    $("phone-write").hidden = false;
    writer.refresh();
  });
  $("phone-write-back").addEventListener("click", () => {
    $("phone-write").hidden = true;
    $("phone-training").hidden = false;
    updateControls();
  });
  $("phone-remember").addEventListener("click", async () => {
    const text = $("phone-text").value.trim();
    if (!text) return;
    try {
      await api("remember", {text}, state.token);
      writer.refresh();
      alert("Für lokale Wortvorschläge gespeichert.");
    } catch (error) {
      alert(error.message, true);
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && state.input && !state.saving) clearInput();
  });

  async function ping() {
    if (!state.token || document.hidden) return;
    try {
      setBand((await api("status", undefined, state.token)).band);
      if (!state.input && !state.saving && (!state.clock || performance.now() - state.clock.at > 35000))
        await resync();
    } catch (error) {
      if (error.status === 403) {
        state.token = null;
        localStorage.removeItem(tokenKey);
        $("phone-training").hidden = true;
      }
      alert(error.message, true);
    }
  }

  async function start() {
    try {
      const key = location.hash.slice(1);
      if (key) {
        const paired = await api("pair", {key});
        state.token = paired.token;
        localStorage.setItem(tokenKey, state.token);
        history.replaceState(null, "", "/");
      } else {
        state.token = localStorage.getItem(tokenKey);
      }
      if (!state.token) throw new Error("Scanne den QR-Code im Neural-Flow-Fenster auf dem PC.");
      setBand((await api("status", undefined, state.token)).band);
      $("phone-training").hidden = false;
      await Promise.all([resync(), loadTarget()]);
      setInterval(ping, 2300);
    } catch (error) {
      $("phone-status").textContent = "Kopplung nötig";
      alert(error.message, true);
    }
  }
  start();
})();
