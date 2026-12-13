"use strict";

(() => {
  const {$, api, bandLabel, connectBand, element, synchronize, wait} = window.FlowUI;
  const keys = "fghj";
  const labels = ["index", "middle", "ring", "little"];
  const fingerNames = ["Zeige", "Mitte", "Ring", "Klein"];
  const cues = {rest: "Ruhe", index: "Zeigefinger", middle: "Mittelfinger", ring: "Ringfinger", little: "Kleiner Finger"};
  const pages = ["learn", "write", "rhythm", "record"];
  const fingerboard = [...$("fingerboard").querySelectorAll("[data-mark]")];
  let task = null, connecting = false;
  let health = {band: {live: false}, model: false, reports: []};
  const books = new Map();
  const phraseBooks = new Map();
  let practiceInterval = null;
  let detectorChosen = false;
  let flashTimer;
  const post = (name, data = {}) => api("pocket-" + name, data);
  const on = (id, event, action) => $(id).addEventListener(event, action);
  const rhythmMarks = plan => plan.map(name => name === "rest" ? "-" : String(labels.indexOf(name))).join("");
  const phrasePractice = pattern => pattern === "phrases" || pattern === "one-phrases";
  const isRhythmText = pattern => ["clocked-text", "clocked-text-short", "one-text"].includes(pattern);
  const isGuidedRhythm = pattern => pattern === "clocked-text-short" && $("rhythm-guide").checked;
  const isSingleRhythm = pattern => pattern === "one-phrases" || pattern === "one-text";
  const phraseBookKey = () => $("rhythm-language").value + ":" + ($("rhythm-pattern").value === "one-phrases");
  function chosenPhrase() {
    const book = phraseBooks.get(phraseBookKey());
    return book?.entries.find(row => row.pattern === $("rhythm-phrase").value);
  }
  function phraseCues(entry, secondFinger) {
    return entry.cues.map(cue => cue === "middle" ? secondFinger : cue);
  }
  const normalizeTrialText = text => (text.toLowerCase().replaceAll("’", "'")
    .match(/[a-zäöüß0-9]+(?:['-][a-zäöüß0-9]+)*/g) || []).join(" ");
  function notice(text, error = false) {
    $("notice").textContent = text;
    $("notice").dataset.error = String(error);
  }
  function bandDisplay(band) {
    health.band = band;
    $("band-state").textContent = bandLabel(band);
    $("band-state").dataset.live = band.live;
    controls();
  }
  function controls() {
    $("band-connect").disabled = !!task || connecting || health.band.live;
    $("band-connect").hidden = health.band.live;
    $("start-learn").disabled = !!task;
    $("start-write").disabled = !!task;
    $("start-test").disabled = !!task;
    const rhythmPattern = $("rhythm-pattern").value;
    const needsPhrase = phrasePractice(rhythmPattern);
    const textTest = isRhythmText(rhythmPattern);
    const selected = chosenPhrase();
    $("start-rhythm").disabled = !!task || !health.band.live || (needsPhrase && !selected);
    $("preview-rhythm").disabled = !!task || !needsPhrase || !selected;
    $("start-record").disabled = !!task || !health.band.live;
    $("fit-pocket").disabled = !!task || health.training || !health.train_windows;
    $("stop").hidden = !task;
    $("finish-test").hidden = !task?.challenge;
    for (const id of ["language", "material", "custom-word", "learn-input", "write-input", "write-book", "test-posture", "test-material", "test-length",
      "band-model", "band-detector", "rhythm-pattern", "rhythm-interval", "rhythm-posture", "rhythm-language",
      "rhythm-phrase", "rhythm-pair", "rhythm-guide", "posture", "role", "record-scope", "donning"]) {
      $(id).disabled = !!task;
    }
    if (textTest || rhythmPattern === "quiet") $("rhythm-interval").disabled = true;
  }
  async function refresh() {
    health = await post("status");
    bandDisplay(health.band);
    const saved = health.reports.reduce((sum, item) => sum + item.takes, 0);
    $("record-count").textContent = saved ? saved + " Rohdatenfenster aus Pocket-Runden gespeichert." : "";
    $("model-controls").hidden = !health.candidate && !health.sprint_candidate && !health.peak_sprint &&
      !health.direct_sprint && !health.direct_meta_sprint;
    $("band-model-choice").hidden = !health.candidate && !health.sprint_candidate && !health.direct_sprint_candidate;
    $("detector-choice").hidden = !health.peak_sprint && !health.direct_sprint && !health.direct_meta_sprint;
    $("meta-detector").hidden = !health.meta_peak_sprint;
    $("meta-detector").disabled = !health.meta_peak_sprint;
    $("direct-detector").hidden = !health.direct_sprint;
    $("direct-detector").disabled = !health.direct_sprint;
    $("direct-meta-detector").hidden = !health.direct_meta_sprint;
    $("direct-meta-detector").disabled = !health.direct_meta_sprint;
    $("fast-meta-detector").hidden = !health.direct_meta_sprint;
    $("fast-meta-detector").disabled = !health.direct_meta_sprint;
    $("personal-meta-detector").hidden = !health.direct_meta_personal_sprint;
    $("personal-meta-detector").disabled = !health.direct_meta_personal_sprint;
    $("switch-meta-detector").hidden = !health.direct_meta_personal_sprint;
    $("switch-meta-detector").disabled = !health.direct_meta_personal_sprint;
    $("transition-meta-detector").hidden = !health.direct_meta_transition_sprint;
    $("transition-meta-detector").disabled = !health.direct_meta_transition_sprint;
    if (!detectorChosen && health.direct_meta_sprint) {
      $("band-detector").value = health.direct_meta_personal_sprint ? "direct_meta_personal_125ms" : "direct_meta_125ms";
    }
    $("fit-state").textContent = health.training ? "Training läuft …" : health.training_exit ?
      "Training fehlgeschlagen. Details stehen im lokalen Trainingsprotokoll." :
      health.direct_sprint_candidate ? "Sprint kalibriert. Modell im Rhythmustest vergleichen." :
      health.candidate && health.sprint_candidate ? "Angepasstes Modell verfügbar." : "";
    $("rhythm-model-state").textContent = health.training ? "Training läuft …" : health.training_exit ?
      "Training fehlgeschlagen. Prüfe, ob die Trainingsrunde klare Kontakte beider Finger und ruhige Pausen enthält." :
      health.direct_meta_transition_sprint ? "Mischrunden-Modell verfügbar. Wähle „Mischrunde · Modell prüfen“ für den Vergleich." : "";
  }
  function speech(value, language = $("language").value, interrupt = true) {
    if (!("speechSynthesis" in window)) return;
    const utterance = new SpeechSynthesisUtterance(value);
    utterance.lang = language === "en" ? "en-US" : "de-DE";
    utterance.rate = 1.05;
    if (interrupt) speechSynthesis.cancel();
    speechSynthesis.speak(utterance);
  }
  function audioBeat(time, hz = 600) {
    const context = task?.audio;
    if (!context || context.state !== "running") return;
    time = Math.max(time ?? context.currentTime, context.currentTime);
    const beep = context.createOscillator(), gain = context.createGain();
    beep.frequency.value = hz;
    gain.gain.setValueAtTime(.095, time);
    gain.gain.exponentialRampToValueAtTime(.001, time + .085);
    beep.connect(gain).connect(context.destination);
    beep.start(time);
    beep.stop(time + .09);
  }
  function selectPage(name) {
    if (task || !pages.includes(name)) return;
    for (const id of pages) $(id).hidden = id !== name;
    for (const button of document.querySelectorAll("[data-page]")) {
      button.setAttribute("aria-pressed", String(button.dataset.page === name));
    }
    notice("");
  }
  function setExpected(mark) {
    fingerboard.forEach((finger, index) => {
      finger.toggleAttribute("data-expected", mark !== undefined && String(index) === mark);
    });
  }
  function showSignals(id, code, progress = -1) {
    $(id).replaceChildren(...Array.from(code, (mark, index) => {
      const chip = element("span", mark === "-" ? "Pause" : fingerNames[Number(mark)]);
      chip.toggleAttribute("data-next", index === progress);
      chip.toggleAttribute("data-done", index < progress);
      return chip;
    }));
  }
  function flash(mark) {
    clearTimeout(flashTimer);
    fingerboard.forEach((finger, index) => finger.toggleAttribute("data-seen", String(index) === mark));
    flashTimer = setTimeout(() => fingerboard.forEach(finger => finger.removeAttribute("data-seen")), 200);
  }
  async function getBook(mode = "full") {
    const language = $("language").value;
    const key = language + mode;
    if (!books.has(key)) {
      const response = await post("book", {language, book: mode});
      const decoded = new Map(response.entries.map(entry => [entry.code, entry.text]));
      for (const [command, code] of Object.entries(response.commands)) decoded.set(code, command);
      const prefixes = new Set([...decoded.keys()].flatMap(code => [...code].slice(1).map((_, i) => code.slice(0, i + 1))));
      const literal = new Map(Object.entries(response.letters).map(([letter, code]) => [code, letter]));
      const literalPrefixes = new Set([...literal.keys()].flatMap(code => [...code].slice(1).map((_, i) => code.slice(0, i + 1))));
      books.set(key, {...response, decoded, prefixes, literal, literalPrefixes});
    }
    return books.get(key);
  }
  async function reference() {
    const data = await getBook($("material").value.startsWith("sprint") ? "sprint" : "full");
    const q = $("filter").value.trim().toLowerCase();
    $("entries").replaceChildren(...data.entries.filter(entry => !q || entry.text.includes(q)).slice(0, 20).map(entry => {
      const li = element("li");
      li.append(element("span", entry.text), element("kbd", [...entry.code].map(mark => keys[mark].toUpperCase()).join(" ")));
      return li;
    }));
  }
  async function stop() {
    const previous = task;
    task = null;
    setExpected();
    controls();
    if (previous?.id && previous.source === "band") {
      try { await post("stop", {id: previous.id}); } catch {}
    }
    if (previous?.audio) await previous.audio.close().catch(() => {});
  }
  function renderLearn(run) {
    const target = run.lesson.steps[run.step];
    const hidden = $("hide-code").checked;
    $("chunk").textContent = target.text;
    $("signals").hidden = hidden;
    showSignals("signals", target.code, run.cursor);
    setExpected(hidden ? undefined : target.code[run.cursor]);
  }
  function learnMark(run, mark) {
    if (!run.lesson || run.closed) return;
    const target = run.lesson.steps[run.step];
    if (mark !== target.code[run.cursor]) {
      run.errors++;
      $("exercise-state").textContent = mark === undefined ? "Kontakt unsicher. Wiederhole ihn." :
        "Erkannt " + fingerNames[mark] + ". Wiederhole das Zeichen.";
      return;
    }
    run.cursor++;
    run.correct++;
    $("exercise-state").textContent = "Erkannt · " + fingerNames[mark];
    if (run.cursor < target.code.length) {
      renderLearn(run);
      return;
    }
    run.step++;
    run.cursor = 0;
    if (run.step < run.lesson.steps.length) {
      renderLearn(run);
      return;
    }
    run.closed = true;
    const seconds = Math.max(.25, (performance.now() - run.started) / 1000);
    const words = run.lesson.steps.reduce((sum, step) => sum + step.words, 0);
    const characters = run.lesson.steps.map(step => step.text).join(" ").length;
    $("metrics").hidden = false;
    $("metric-wpm").textContent = words > 1 ? (words * 60 / seconds).toFixed(1) : "–";
    $("metric-standard-wpm").textContent = words > 1 ? (characters * 12 / seconds).toFixed(1) : "–";
    $("metric-accuracy").textContent = run.correct + "/" + (run.correct + run.errors);
    $("metric-source").textContent = run.source === "band" ? "sEMG" : "Tasten";
    $("exercise-state").textContent = "Runde fertig · " + words + (words === 1 ? " Wort · " : " Wörter · ") +
      seconds.toFixed(1) + " Sekunden";
    stop();
  }
  function writeText(run) {
    $("transcript").value = [...run.words, run.literal].filter(Boolean).join(" ");
    if (run.challenge) {
      $("test-progress").textContent = run.words.length + " eingegeben · " + run.challenge.words + " vorgegeben";
    }
  }
  function commitWords(run, text) {
    run.words.push(...text.split(" "));
    if ($("write-audio").checked) speech(text, $("language").value, false);
  }
  function writeMark(run, mark) {
    if (mark === undefined) {
      run.prefix = "";
      $("write-state").textContent = "Kontakt unsicher. Beginne die aktuelle Folge erneut.";
      showSignals("write-code", "");
      return;
    }
    run.prefix += mark;
    $("write-state").textContent = "Erkannt · " + fingerNames[mark];
    if (run.spelling) {
      const char = run.data.literal.get(run.prefix);
      if (char) {
        if (char === " ") {
          if (run.literal) commitWords(run, run.literal);
          run.spelling = false;
          run.literal = "";
          run.literalShift = false;
        } else if (char === "<shift>") {
          run.literalShift = true;
        } else if (char === "<erase>") {
          run.literal = run.literal.slice(0, -1);
        } else {
        if (run.literalShift) run.literal += char === "ß" ? "ẞ" : char.toUpperCase();
        else run.literal += char;
          run.literalShift = false;
        }
        run.prefix = "";
      } else if (!run.data.literalPrefixes.has(run.prefix)) {
        $("write-state").textContent = "Buchstabenfolge unbekannt. Beginne den Buchstaben erneut.";
        run.prefix = "";
      }
    } else {
      const decoded = run.data.decoded.get(run.prefix);
      if (decoded) {
        if (decoded === "<literal>") run.spelling = true;
        else if (decoded === "<delete>") run.words.pop();
        else commitWords(run, decoded);
        run.prefix = "";
      } else if (!run.data.prefixes.has(run.prefix)) {
        $("write-state").textContent = "Folge unbekannt. Beginne das Wort erneut.";
        run.prefix = "";
      }
    }
    writeText(run);
    if (run.spelling) $("write-state").textContent += " · Buchstabieren";
    showSignals("write-code", run.prefix);
  }

  async function writeReference() {
    const data = await getBook($("write-book").value);
    const descriptions = {" ": "Wort beenden", "<shift>": "Großschreibung", "<erase>": "Buchstabe löschen"};
    $("write-letters").replaceChildren(...Object.entries(data.letters).map(([char, code]) => {
      const row = element("li");
      row.append(element("span", descriptions[char] || char), element("kbd", [...code].map(mark => keys[mark].toUpperCase()).join(" ")));
      return row;
    }));
  }
  function markInput(mark, source) {
    const run = task;
    if (!run || run.source !== source) return;
    if (mark !== undefined) flash(mark);
    if (run.mode === "learn") learnMark(run, mark);
    if (run.mode === "write" && run.data) {
      writeMark(run, mark);
      if (run.challenge && !run.spelling && run.words.length >= run.challenge.words &&
          normalizeTrialText($("transcript").value) === run.challenge.target) {
        finishTest();
      }
    }
  }
  async function runBand(run) {
    if (!health.band.live) throw new Error("Verbinde das Band.");
    const candidate = $("band-model").value === "candidate";
    const detector = run.sprint ? $("band-detector").value : "release";
    const key = detector === "direct_meta_transition_125ms" ? "direct_meta_transition_sprint" :
      ["direct_meta_personal_125ms", "direct_meta_personal_switch"].includes(detector) ? "direct_meta_personal_sprint" :
      ["direct_meta", "direct_meta_125ms"].includes(detector) ? "direct_meta_sprint" :
      detector === "direct" ? (candidate ? "direct_sprint_candidate" : "direct_sprint") :
      detector === "meta_peak" ? "meta_peak_sprint" :
      detector === "peak" ? (candidate ? "peak_sprint_candidate" : "peak_sprint") :
        candidate ? (run.sprint ? "sprint_candidate" : "candidate") : (run.sprint ? "sprint_model" : "model");
    if (!health[key]) throw new Error("Das Bandmodell steht noch nicht bereit.");
    notice("Lass die Hand für die Ruhemessung kurz locker.");
    await wait(1400);
    if (task !== run) return false;
    const armed = await post("arm", {sprint: run.sprint, candidate, detector});
    run.id = armed.id;
    if (task !== run) {
      await post("stop", {id: run.id});
      return false;
    }
    notice("");
    return true;
  }
  async function followBand(run) {
    while (task === run) {
      const result = await post("live", {id: run.id});
      if (task !== run) return;
      if (result.gap) markInput(undefined, "band");
      for (const event of result.events) {
        const index = labels.indexOf(event.label);
        markInput(index === -1 ? undefined : String(index), "band");
      }
      await wait(90);
    }
  }
  async function start(mode, test = false) {
    if (task) return;
    const sprint = (mode === "learn" ? $("material") : $("write-book")).value.startsWith("sprint");
    const run = {mode, sprint, source: $(mode + "-input").value, step: 0, cursor: 0, errors: 0, correct: 0,
      words: [], literal: "", prefix: "", spelling: false};
    task = run;
    controls();
    notice("");
    try {
      if (mode === "learn") {
        $("metrics").hidden = $("exercise").hidden = true;
        const response = await post("lesson", {language: $("language").value, mode: $("material").value,
          word: $("custom-word").value});
        if (task !== run) return;
        if (run.source === "band" && !await runBand(run)) return;
        run.lesson = response;
        $("exercise").hidden = false;
        $("prompt").textContent = run.lesson.text;
        $("exercise-state").textContent = "Bereit";
        run.started = performance.now();
        renderLearn(run);
        if ($("audio").checked) speech(run.lesson.text);
      } else {
        $("test-prompt").hidden = true;
        $("test-progress").hidden = true;
        $("test-result").textContent = "";
        run.data = await getBook($("write-book").value);
        if (task !== run) return;
        if (run.source === "band" && !await runBand(run)) return;
        if (test) {
          const challenge = await post("text-trial", {language: $("language").value,
            mode: run.sprint ? $("test-material").value : "open", posture: $("test-posture").value, source: run.source,
            live_id: run.id, long: $("test-length").value === "long"});
          if (task !== run) return;
          run.challenge = {...challenge, target: normalizeTrialText(challenge.text)};
          run.started = performance.now();
          $("test-prompt").textContent = challenge.text;
          $("test-prompt").hidden = $("test-progress").hidden = false;
          controls();
          speech(challenge.text.replaceAll(" / ", ". "));
        }
        writeText(run);
        showSignals("write-code", "");
        const names = code => [...code].map(mark => fingerNames[mark]).join(" · ");
        const literal = run.data.commands["<literal>"];
        const help = ["Wort löschen " + names(run.data.commands["<delete>"])];
        if (literal) help.unshift("Buchstabieren " + names(literal), "Buchstabieren beenden " + names(run.data.letters[" "]));
        $("write-help").textContent = help.join(" | ");
        $("write-state").textContent = "Bereit";
      }
      if (run.source === "band") await followBand(run);
    } catch (error) {
      if (task === run) {
        await stop();
        notice(error.message, true);
      }
    }
  }
  async function finishTest() {
    const run = task;
    if (!run?.challenge || run.scoring) return;
    run.scoring = true;
    try {
      const report = await post("score-text", {id: run.challenge.id, written: $("transcript").value,
        elapsed: Math.max(.1, (performance.now() - run.started) / 1000)});
      if (task !== run) return;
      if (typeof report.transcript === "string") $("transcript").value = report.transcript;
      $("test-result").textContent = (run.source === "keys" ? "Tasten" : "sEMG") + " · " +
        report.seconds.toFixed(1) + " s · " +
        report.text_words_per_minute.toFixed(1) + " Textwörter/min · " +
        report.corrected_standard_wpm.toFixed(1) + " fehlerbereinigte WPM · " +
        (100 * report.word_error_rate).toFixed(1) + " % Wortfehlerrate";
      await stop();
    } catch (error) {
      if (task === run) {
        run.scoring = false;
        notice(error.message, true);
      }
    }
  }
  function showPhrasePreview() {
    const entry = chosenPhrase();
    showSignals("rhythm-preview", entry ? rhythmMarks(phraseCues(entry, $("rhythm-pair").value)) : "");
    controls();
  }
  function rhythmInstructions() {
    const pattern = $("rhythm-pattern").value;
    const quiet = pattern === "quiet";
    $("rhythm-guide-row").hidden = pattern !== "clocked-text-short";
    $("rhythm-interval-row").hidden = quiet;
    $("start-rhythm").textContent = quiet ? "Messung starten" : "Rhythmus messen";
    $("rhythm-instructions").textContent = isGuidedRhythm(pattern) ?
      "Folge den vier Feldern zur aktuellen Phrase. Beim Feld „Pause“ bleibt die Hand locker." :
      isRhythmText(pattern) ?
        "Gib jede Phrase aus dem Gedächtnis ein. Der hohe Ton markiert ihren Anfang. Halte die Pausen der Fingerfolge ein." :
        quiet ? "Bewege dich wie in der gewählten Haltung. Lass absichtliche Fingerkontakte aus." :
          "Nach zwei tiefen Tönen kommt der Rhythmus. Berühre den Daumen auf jedem hellen Ton einmal kurz.";
  }
  async function refreshPhrases() {
    const pattern = $("rhythm-pattern").value;
    const practice = phrasePractice(pattern);
    const single = isSingleRhythm(pattern);
    const textTest = isRhythmText(pattern);
    rhythmInstructions();
    $("rhythm-phrase-controls").hidden = !practice && !textTest;
    $("rhythm-single-phrase").hidden = $("rhythm-preview").hidden = $("preview-rhythm").hidden = !practice;
    $("rhythm-pair-row").hidden = single;
    if (textTest) {
      practiceInterval ??= $("rhythm-interval").value;
      $("rhythm-interval").value = pattern === "clocked-text-short" ? "400" : "300";
    } else if (practiceInterval !== null) {
      $("rhythm-interval").value = practiceInterval;
      practiceInterval = null;
    }
    if (!practice) {
      controls();
      return;
    }
    const language = $("rhythm-language").value;
    const key = phraseBookKey();
    const previous = $("rhythm-phrase").value;
    showPhrasePreview();
    try {
      if (!phraseBooks.has(key)) phraseBooks.set(key, await post("clocked-phrases", {language, single}));
      if (phraseBookKey() !== key || $("rhythm-pattern").value !== pattern) return;
      const {entries} = phraseBooks.get(key);
      $("rhythm-phrase").replaceChildren(...entries.map(entry => {
        const option = element("option", entry.text);
        option.value = entry.pattern;
        return option;
      }));
      $("rhythm-phrase").value = entries.some(entry => entry.pattern === previous) ? previous : entries[0].pattern;
      showPhrasePreview();
    } catch (error) {
      notice(error.message, true);
    }
  }
  function rhythmFeedback(result, readable) {
    const requested = $("band-detector").value;
    const name = [requested, "direct_ring_joint", "direct_ring", "direct_meta_personal_125ms", "direct_meta", "release"]
      .find(key => result.scores[key]?.attempts);
    if (!name) return;
    const changes = result.scores[name].attempts.flatMap((attempt, i) => {
      const {expected, observed, extras} = attempt;
      if (expected === "rest" && observed === null) return [];
      if (observed === expected && !extras) return [];
      const observedLabel = observed ? cues[observed] : "keinen Kontakt";
      const extraLabel = extras ? " · " + extras + " zusätzlich" : "";
      return [element("li", "Takt " + (i + 1) + " · " + cues[expected] + " erwartet, " + observedLabel + " erkannt" + extraLabel)];
    });
    if (!changes.length) return;
    const details = element("details");
    const list = element("ul");
    list.append(...changes);
    details.append(element("summary", "Abweichungen je Takt · " + readable[name]), list);
    $("rhythm-results").append(details);
  }
  function showRhythmText(name, value) {
    const text = value.correct_text_words_per_minute.toFixed(1) + " korrekte Textwörter/min · " +
      value.corrected_standard_wpm.toFixed(1) + " fehlerbereinigte WPM · " +
      (value.word_error_rate * 100).toFixed(1) + " % Wortfehlerrate · " +
      value.incorrect_phrases + " falsche und " + value.rejected_phrases + " verworfene Phrasen";
    const including = value.including_calibration_wpm === undefined ? "" :
      " · " + value.including_calibration_wpm.toFixed(1) + " Textwörter/min inklusive Kalibrierung";
    $("rhythm-results").append(element("p", name + " · " + text + including));
    const transcript = element("details");
    transcript.append(element("summary", "Erkannter Text · " + name),
      element("p", value.written || "Keine Phrase ausgegeben."));
    $("rhythm-results").append(transcript);
  }
  async function startRhythm(preview = false) {
    if (task || !("AudioContext" in window)) {
      if (!task) notice("Der Browser kann den Rhythmuston nicht abspielen.", true);
      return;
    }
    const run = {mode: "rhythm", source: "rhythm", audio: new AudioContext()};
    task = run;
    controls();
    notice("");
    try {
      await run.audio.resume();
      const interval = Number($("rhythm-interval").value);
      const pattern = $("rhythm-pattern").value;
      const textTest = isRhythmText(pattern);
      const single = isSingleRhythm(pattern);
      const entry = phrasePractice(pattern) ? chosenPhrase() : null;
      const second = $("rhythm-pair").value;
      const ring = !single && (!!entry || textTest) && second === "ring";
      const mixed = pattern === "transitions" || pattern === "transitions-check";
      const cueFinger = mixed ? "middle" : second;
      if (phrasePractice(pattern) && !entry) throw new Error("Wähle eine Phrase.");
      let plan, begin;
      if (preview) {
        const {repetitions, pilot = []} = phraseBooks.get(phraseBookKey());
        const repeated = Array.from({length: repetitions}, () => phraseCues(entry, second)).flat();
        const schedule = [...pilot, ...repeated];
        plan = {interval, cues: schedule, duration_ms: (schedule.length - 1) * interval, phrase: entry.text,
          pilot_count: pilot.length};
        begin = performance.now() + 1800;
      } else {
        const clock = await synchronize();
        if (task !== run) return;
        const language = $("rhythm-language").value;
        const words = pattern === "clocked-text" ? 100 : 50;
        const selected = textTest ? (single ? "one-pilot-phrase-" : "phrase-") + language + "-" + words :
          (entry?.pattern ?? pattern);
        const paired = ring ? "ring-" + selected : selected;
        plan = await post("rhythm-start", {posture: $("rhythm-posture").value,
          pattern: isGuidedRhythm(pattern) ? "guided-" + paired : paired, interval});
        begin = plan.start_ms - clock.offset;
      }
      if (task !== run) return;
      const audioStart = run.audio.currentTime + (begin - performance.now()) / 1000;
      if (audioStart - run.audio.currentTime < (plan.interval * 2 + 100) / 1000) {
        throw new Error("Die Verbindung war für diesen Durchlauf zu langsam. Starte die Messung erneut.");
      }
      const names = rhythmMarks(plan.cues);
      const contacts = plan.cues.filter(name => name !== "rest").length;
      const pauses = plan.cues.length - contacts;
      const quiet = plan.cues.length === 0;
      const pilot = plan.pilot_count || 0;
      const phraseBeats = plan.phrase_beats || 4;
      $("rhythm-run").hidden = false;
      $("rhythm-codes").hidden = textTest && !plan.guided;
      $("rhythm-next-phrase").hidden = !textTest;
      $("rhythm-phrase-text").hidden = !plan.phrase;
      $("rhythm-phrase-text").textContent = plan.pilot_count ? "Kalibrierung, dann · " + plan.phrase : plan.phrase || "";
      $("rhythm-cue").textContent = textTest ? (pilot ? "Kalibrierung" : plan.phrases[0]) : "Bereit";
      if (textTest) $("rhythm-next-phrase").textContent = pilot ? "Erste Phrase · " + plan.phrases[0] : "Danach · " + plan.phrases[1];
      $("rhythm-state").textContent = quiet ? "Zwischen Start- und Endton nicht tippen." :
        textTest ? (pilot ? "Kalibrierung · Tief bedeutet Pause, hell bedeutet Zeigefinger." :
          "Der hohe Ton markiert den Anfang jeder Phrase.") :
        single ? "Tief · Pause. Hell · Zeigefinger." :
        plan.phrase || mixed ? "Tief · Pause. Mittel · Zeigefinger. Hoch · " + cues[cueFinger] + "." :
        pauses ? "Tiefer Ton · Pause. Heller Ton · mit dem angezeigten Finger tippen." :
          "Hand bis zum ersten hellen Ton locker lassen.";
      $("rhythm-results").replaceChildren();
      if (!textTest) showSignals("rhythm-codes", names);
      if (plan.guided) showSignals("rhythm-codes", names.slice(0, phraseBeats));
      audioBeat(audioStart - 2 * plan.interval / 1000, 360);
      audioBeat(audioStart - plan.interval / 1000, 360);
      if (quiet) {
        audioBeat(audioStart, 690);
        audioBeat(audioStart + plan.duration_ms / 1000, 360);
      } else {
        for (let i = 0; i < plan.cues.length; i++) {
          const cue = plan.cues[i];
          const tone = textTest && i >= pilot ? ((i - pilot) % phraseBeats === 0 ? 860 : 640) :
            cue === "rest" ? 460 : (plan.phrase || mixed) && cue === cueFinger ? 880 : 690;
          audioBeat(audioStart + i * plan.interval / 1000, tone);
        }
      }
      const end = begin + plan.duration_ms + (quiet ? 1000 : 740);
      let active = -2;
      while (task === run && performance.now() < end) {
        if (quiet && performance.now() >= begin) {
          $("rhythm-cue").textContent = "Ohne Tippen";
          $("rhythm-state").textContent = Math.ceil(Math.max(0, begin + plan.duration_ms - performance.now()) / 1000) + " s";
        }
        const index = Math.floor((performance.now() - begin) / plan.interval);
        if (index >= 0 && index < names.length && index !== active) {
          active = index;
          if (textTest && index >= pilot) {
            const block = Math.floor((index - pilot) / phraseBeats);
            $("rhythm-cue").textContent = plan.phrases[block];
            $("rhythm-next-phrase").hidden = block + 1 >= plan.phrases.length;
            $("rhythm-next-phrase").textContent = plan.phrases[block + 1] ? "Danach · " + plan.phrases[block + 1] : "";
            $("rhythm-state").textContent = "Phrase " + (block + 1) + "/" + plan.phrases.length;
            if (plan.guided) {
              const phraseStart = block * phraseBeats;
              showSignals("rhythm-codes", names.slice(phraseStart, phraseStart + phraseBeats), index - phraseStart);
            }
          } else if (textTest) {
            $("rhythm-cue").textContent = cues[plan.cues[index]];
            $("rhythm-state").textContent = "Kalibrierung · " + (index + 1) + "/" + pilot;
          } else {
            $("rhythm-cue").textContent = cues[plan.cues[index]];
            if (plan.pilot_count && index === plan.pilot_count) $("rhythm-phrase-text").textContent = plan.phrase;
            $("rhythm-state").textContent = (index + 1) + "/" + names.length;
            showSignals("rhythm-codes", names, index);
          }
        }
        await wait(35);
      }
      if (task !== run) return;
      if (preview) {
        $("rhythm-cue").textContent = "Probelauf fertig";
        $("rhythm-state").textContent = "Verbinde das Band, um die Phrase zu messen.";
        await stop();
        return;
      }
      $("rhythm-next-phrase").hidden = true;
      $("rhythm-cue").textContent = "Auswertung";
      $("rhythm-state").textContent = "Alle Verfahren prüfen denselben Mitschnitt.";
      const result = await post("rhythm-finish", {id: plan.id});
      if (task !== run) return;
      const readable = {release: "Kontakt und Loslassen", peak: "Kurze Spitzen", meta_peak: "Kurze Spitzen mit Meta-Training",
        direct: "Direkter Kontaktbeginn", direct_fit: "Direkter Kontaktbeginn · angepasst",
        direct_ring: "Zeige und Ring · historische Aufnahmen", direct_ring_fit: "Zeige und Ring · angepasst",
        direct_ring_foreign: "Zeige und Ring · Fremdgestentraining",
        direct_ring_foreign_fit: "Zeige und Ring · Fremdgestentraining, angepasst",
        direct_ring_joint: "Zeige und Ring · mit Fremdgestenfilter",
        direct_ring_joint_fit: "Zeige und Ring · mit Fremdgestenfilter, angepasst",
        direct_aligned: "Angepasst · mit Kanalausrichtung",
        direct_meta: "Direkter Kontaktbeginn mit Meta-Training",
        direct_meta_personal: "Persönlich kalibriert",
        direct_meta_personal_125ms: "Persönlich kalibriert · kürzere Sperre",
        direct_meta_personal_switch: "Persönlich kalibriert · schnelle Fingerwechsel",
        direct_meta_transition: "Mit Mischrunden trainiert",
        direct_meta_transition_125ms: "Mit Mischrunden trainiert · kurze Sperre",
        direct_fit_125ms: "Angepasst · kürzere Sperre",
        direct_meta_125ms: "Meta-Training · kürzere Sperre"};
      for (const [name, score] of Object.entries(result.scores)) {
        if (score.text) {
          showRhythmText(readable[name], score.text);
          if (score.text_with_pilot) showRhythmText(readable[name] + " · mit Taktkalibrierung", score.text_with_pilot);
          else if (single) $("rhythm-results").append(element("p", "Kalibrierung · Kontakte und Pausen waren zu ähnlich."));
          const confirmed = score.text_with_pilot_confirmed || score.text_confirmed;
          if (confirmed) {
            const label = score.text_with_pilot_confirmed ? "Mit Taktkalibrierung und Bestätigung" : "Mit Bestätigung";
            showRhythmText(readable[name] + " · " + label, confirmed);
          }
          continue;
        }
        const summary = quiet ? score.extra + " ungewollte Auslösungen · " + score.rejected + " unsichere Kontakte" :
          score.correct + "/" + contacts + " richtig · " + score.wrong + " verwechselt · " +
          score.missed + " verpasst · " + score.extra + " zusätzlich" +
          (pauses ? " · " + score.rest_clean + "/" + pauses + " Pausen ohne Auslösung" : "");
        $("rhythm-results").append(element("p", readable[name] + " · " + summary));
        if (score.phrase_false_activations) {
          const formats = {four_slow: "im Vierertakt bei 2,5", four_fast: "im Vierertakt bei 3,3",
            seven_corrected: "im Siebentakt mit Korrektur", seven_exact: "im Siebentakt exakt",
            seven_confirmed: "im Siebentakt mit Bestätigung"};
          const outputs = Object.entries(score.phrase_false_activations)
            .map(([format, value]) => value.maximum_phrases + " " + formats[format]);
          $("rhythm-results").append(element("p", "Ungewollte Phrasen · " + outputs.join(" · ")));
        }
        if (score.clocked) {
          const blocks = score.clocked;
          $("rhythm-results").append(element("p", "Ganze Taktfolgen · " + blocks.correct + "/" + blocks.blocks +
            " richtig · " + blocks.wrong + " falsch · " + blocks.rejected + " verworfen" +
            (blocks.foreign_blocks ? " · " + blocks.foreign_blocks + " mit Fremdgeste" : "")));
        }
        if (score.one_finger) {
          const blocks = score.one_finger;
          $("rhythm-results").append(element("p", "Siebentakt · " + blocks.correct + "/" + blocks.blocks +
            " richtig · " + blocks.exact + " ohne Korrektur · " + blocks.wrong + " falsch · " + blocks.rejected + " verworfen"));
        }
        if ("one_finger_pilot" in score) {
          const tuned = score.one_finger_pilot;
          $("rhythm-results").append(element("p", tuned ? "Mit Taktkalibrierung · " + tuned.correct + "/" + tuned.blocks +
            " richtig · " + tuned.wrong + " falsch · " + tuned.rejected + " verworfen" :
            "Taktkalibrierung · Kontakte und Pausen waren im Vorlauf nicht klar getrennt."));
        }
        const confirmed = score.one_finger_pilot?.confirmed || score.one_finger?.confirmed;
        if (confirmed) {
          $("rhythm-results").append(element("p", "Mit Bestätigung · " + confirmed.correct + "/" + confirmed.blocks +
            " richtig · " + confirmed.wrong + " falsch · " + confirmed.rejected + " verworfen"));
        }
      }
      if (!quiet && !textTest) rhythmFeedback(result, readable);
      const tempo = (1000 / plan.interval).toLocaleString("de-DE", {maximumFractionDigits: 1});
      const withGuide = result.guided ? " · mit Fingeranzeige" : "";
      $("rhythm-state").textContent = textTest ? result.expected_words + " vorgegebene Wörter · " + tempo +
        " Taktschläge pro Sekunde" + withGuide :
        quiet ? result.quiet_seconds + " Sekunden ohne absichtliche Kontakte · Höchstwert aus vier Taktstarts je Format" :
        (result.beats_per_second ?? result.contacts_per_second).toFixed(1) + " Taktschläge pro Sekunde vorgegeben";
      if (pattern === "transitions") {
        const training = await post("fit-transitions", {posture: $("rhythm-posture").value});
        if (task !== run) return;
        if (!training.started) notice("Ein Training läuft bereits. Die neue Mischrunde wurde gespeichert.");
        await refresh();
      }
      await stop();
    } catch (error) {
      if (task === run) {
        await stop();
        notice(error.message, true);
      }
    }
  }
  async function recordOne(run) {
    if (task !== run) return;
    $("record-retry").hidden = true;
    const label = run.round.cues[run.position];
    $("record-cue").textContent = cues[label];
    $("record-state").textContent = (run.position + 1) + "/" + run.round.cues.length + " · Auf Signal warten";
    speech(cues[label], "de");
    await wait(1150);
    if (task !== run) return;
    const at = Math.round(performance.now() + run.clock.offset);
    $("record-state").textContent = "Jetzt · " + (label === "rest" ? "Hand locker lassen" : "Einmal kurz berühren");
    audioBeat();
    await wait(1010);
    if (task !== run) return;
    try {
      const saved = await post("take", {id: run.round.id, position: run.position, at});
      if (task !== run) return;
      run.position++;
      if (run.position === run.round.cues.length) {
        $("record-cue").textContent = "Runde gespeichert";
        $("record-state").textContent = run.position + " erfasste Fenster";
        await stop();
        if (run.short && run.role === "train") {
          try {
            await post("fit", {short: true});
          } catch (error) {
            notice(error.message, true);
          }
        }
        await refresh();
        return;
      }
      $("record-state").textContent = saved.weak ? "Kein deutlicher Kontakt · als verpasst gespeichert" : "Lockerlassen";
      await wait(550);
      return recordOne(run);
    } catch (error) {
      if (task === run) {
        $("record-state").textContent = error.message;
        $("record-retry").hidden = false;
      }
    }
  }
  async function startRecord() {
    if (task) return;
    const run = {mode: "record", source: "record", position: 0, role: $("role").value,
      short: $("record-scope").value === "short"};
    if ("AudioContext" in window) {
      run.audio = new AudioContext();
      run.audio.resume().catch(() => {});
    }
    task = run;
    controls();
    notice("");
    try {
      run.clock = await synchronize();
      if (task !== run) return;
      run.round = await post("round", {posture: $("posture").value, role: run.role, donning: $("donning").value,
        short: run.short});
      if (task !== run) return;
      $("recording").hidden = false;
      await recordOne(run);
    } catch (error) {
      if (task === run) {
        await stop();
        notice(error.message, true);
      }
    }
  }

  document.querySelectorAll("[data-page]").forEach(button => button.addEventListener("click", () => selectPage(button.dataset.page)));
  fingerboard.forEach(button => button.addEventListener("click", () => markInput(button.dataset.mark, "keys")));
  document.addEventListener("keydown", event => {
    if (!task || task.source !== "keys" || event.repeat || event.altKey || event.ctrlKey || event.metaKey ||
        /^(INPUT|SELECT|TEXTAREA)$/.test(event.target.tagName)) return;
    const index = keys.indexOf(event.key.toLowerCase());
    if (index >= 0 && event.key.length === 1) {
      event.preventDefault();
      markInput(String(index), "keys");
    }
  });
  on("start-learn", "click", () => start("learn"));
  on("start-write", "click", () => start("write"));
  on("start-test", "click", () => start("write", true));
  on("finish-test", "click", finishTest);
  on("start-rhythm", "click", () => startRhythm());
  on("preview-rhythm", "click", () => startRhythm(true));
  on("rhythm-pattern", "change", refreshPhrases);
  on("rhythm-guide", "change", rhythmInstructions);
  on("rhythm-language", "change", refreshPhrases);
  on("rhythm-phrase", "change", showPhrasePreview);
  on("rhythm-pair", "change", showPhrasePreview);
  on("start-record", "click", startRecord);
  on("fit-pocket", "click", async () => {
    try {
      await post("fit");
      await refresh();
    } catch (error) {
      notice(error.message, true);
    }
  });
  on("band-model", "change", () => {
    if ($("band-model").value === "candidate" && health.direct_sprint_candidate && !health.sprint_candidate) {
      detectorChosen = true;
      $("band-detector").value = "direct";
    }
  });
  on("band-detector", "change", () => { detectorChosen = true; });
  on("stop", "click", () => { stop(); notice("Gestoppt."); });
  on("record-retry", "click", () => { if (task?.mode === "record") recordOne(task); });
  on("hide-code", "change", () => { if (task?.lesson) renderLearn(task); });
  const refreshReference = () => reference().catch(error => notice(error.message, true));
  $("learn").querySelector("details").addEventListener("toggle", refreshReference);
  on("language", "change", () => { if ($("learn").querySelector("details").open) refreshReference(); });
  on("material", "change", () => {
    $("custom-word-row").hidden = $("material").value !== "sprint-own";
    if ($("learn").querySelector("details").open) refreshReference();
  });
  const refreshWriteReference = () => writeReference().catch(error => notice(error.message, true));
  on("write-reference", "toggle", refreshWriteReference);
  on("write-book", "change", () => { if ($("write-reference").open) refreshWriteReference(); });
  on("filter", "input", refreshReference);
  on("band-connect", "click", async () => {
    if (connecting) return;
    connecting = true;
    controls();
    notice("Halte bei der Bandsuche die Taste, bis die LED schnell weiß blinkt.");
    try {
      await connectBand(null, bandDisplay, () => connecting);
      await refresh();
      notice("");
    } catch (error) {
      notice(error.message, true);
    } finally {
      connecting = false;
      controls();
    }
  });
  refresh().catch(error => notice(error.message, true));
  setInterval(() => { if (!task && !connecting && !document.hidden) refresh().catch(() => {}); }, 2600);
})();
