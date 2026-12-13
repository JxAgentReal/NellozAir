"use strict";

(() => {
  const {$, api, bandLabel, bindSuggestions, connectBand, element, id, showNotice, synchronize, trainingCue, wait} = window.FlowUI;
  const state = {air: null, taking: null, live: null, status: null, connecting: false};
  let invitation, pairingBusy = false, airRequest = 0;
  const notice = (message, error) => showNotice($("status"), message, error);
  const writer = bindSuggestions($("compose"), $("suggestions"));

  function refreshButtons() {
    const fitted = state.status?.training?.model;
    const live = state.status?.band?.live;
    const summary = state.status?.anchor_samples;
    const training = state.status?.training?.running;
    $("band-start").disabled = !!live || state.connecting;
    $("band-start").textContent = live ? "Band verbunden" : state.connecting ? "Band wird verbunden" : "Band verbinden";
    $("air-record").disabled = !!state.taking || !state.air || !live || !!state.live;
    $("air-stop").hidden = !state.taking;
    $("air-mode").disabled = $("air-role").disabled = !!state.taking;
    $("listen-start").disabled = !live || !fitted || !!state.live || !!state.taking;
    $("listen-stop").hidden = !state.live;
    $("train-now").disabled = !summary || summary.train < 12 || Object.keys(summary.labels).length < 3 || !!training;
    $("test-now").disabled = !summary?.test || !fitted || !!training;
  }

  function setBand(band) {
    if (!state.status) state.status = {};
    state.status.band = band;
    $("band-status").textContent = bandLabel(band);
    $("band-status").dataset.live = String(band.live);
    refreshButtons();
  }

  function showStats(status) {
    state.status = status;
    setBand(status.band);
    const samples = status.anchor_samples, work = status.training, fitted = work.model;
    $("train-count").textContent = samples.train.toLocaleString("de-DE");
    const wordCount = Object.keys(samples.labels).length;
    $("vocab-count").textContent = wordCount.toLocaleString("de-DE");
    $("test-count").textContent = samples.test.toLocaleString("de-DE");
    if (work.running) {
      $("model-state").textContent = work.evaluating ? "Prüfaufnahmen werden ausgewertet …" :
        work.epoch ? "Trainiert · Durchgang " + work.epoch + " / " + work.epochs :
          work.action === "evaluate" ? "Auswertung startet …" : "Trainingsdaten werden gelesen …";
    } else if (work.error) {
      $("model-state").textContent = work.error;
    } else if (fitted) {
      $("model-state").textContent = "H-Modell geladen · " + fitted.examples + " Wortaufnahmen für " +
        fitted.vocabulary + " Wörter";
    } else {
      $("model-state").textContent = "Das H-Modell trainiert ab 12 Aufnahmen mit mindestens drei verschiedenen Wörtern.";
    }
    const scores = fitted?.metrics;
    const lines = scores ? [
      [scores.seen, "Bekannte Wörter"],
      [scores.novel, "Neue Wörter"],
      [scores.air, "Ohne Handy"],
    ].filter(([score]) => score?.n).map(([score, label]) =>
      element("li", label + " · " + score.top1 + "/" + score.n + " richtig" +
        (score.top3 !== undefined ? " · " + score.top3 + "/" + score.n + " unter den ersten drei" : ""))) : [];
    $("metrics").replaceChildren(...lines);
    $("metrics").hidden = !lines.length;
    $("pair-disconnect").hidden = !status.phones;
    $("pair-state").textContent = status.phones ? status.phones + " Handy im Training" :
      invitation?.url ? "Kopplungscode ist 10 Minuten gültig." :
        invitation?.issue || "Handy-Verbindung wird vorbereitet";
  }

  async function health() {
    try {
      const status = await api("status");
      showStats(status);
      if (!status.phones && invitation?.expires_ms < Date.now() && !document.hidden) await pairing();
    }
    catch { if (!state.status) notice("Neural Flow erreicht den lokalen Dienst gerade nicht.", true); }
  }

  async function pairing(renew = false, disconnect = false) {
    if (pairingBusy) return;
    pairingBusy = true;
    try {
      invitation = await api(disconnect ? "disconnect" : "invitation", renew || disconnect ? {} : undefined);
      $("pair-qr").hidden = !invitation.qr;
      $("pair-copy").disabled = !invitation.url;
      $("pair-renew").disabled = !invitation.url;
      $("pair-link").value = invitation.url || "";
      $("pair-link").hidden = true;
      $("pair-state").textContent = invitation.url ? "Kopplungscode ist 10 Minuten gültig." : invitation.issue;
      if (invitation.qr) $("pair-qr").src = "/pair.png?at=" + Date.now();
      await health();
    } catch (error) {
      notice(error.message, true);
    } finally {
      pairingBusy = false;
    }
  }
  $("pair-renew").addEventListener("click", () => pairing(true));
  $("pair-disconnect").addEventListener("click", () => pairing(false, true));
  $("pair-copy").addEventListener("click", async () => {
    if (!invitation?.url) return;
    try {
      await navigator.clipboard.writeText(invitation.url);
      notice("Handy-Link kopiert.");
    } catch {
      $("pair-link").hidden = false;
      $("pair-link").focus();
      $("pair-link").select();
    }
  });

  $("band-start").addEventListener("click", async () => {
    if (state.connecting) return;
    state.connecting = true;
    notice("Halte die Bandtaste bei der Suche etwa drei Sekunden, bis die LED schnell weiß blinkt.");
    refreshButtons();
    try {
      await connectBand(null, setBand, () => state.connecting);
      if (state.status?.band.live) notice("");
    } catch (error) {
      notice(error.message, true);
    } finally {
      state.connecting = false;
      refreshButtons();
    }
  });
  for (const [button, action] of [["train-now", "train"], ["test-now", "evaluate"]]) {
    $(button).addEventListener("click", async () => {
      $(button).disabled = true;
      try { await api("model", {action}); }
      catch (error) { notice(error.message, true); }
      finally { health(); }
    });
  }

  function airCue(phase, detail) {
    $("air-cue").dataset.phase = phase;
    $("air-note").textContent = detail;
  }

  function renderAir(target) {
    state.air = target;
    $("air-line").textContent = target.sentence + " · Wort " + (target.word_index + 1) + "/" + target.words.length;
    const source = $("air-source");
    source.hidden = !target.source;
    if (target.source) {
      source.href = "https://tatoeba.org/en/sentences/show/" + encodeURIComponent(target.source.id);
      source.textContent = ["Tatoeba", target.source.author].filter(Boolean).join(" · ");
    }
    trainingCue($("air-word"), target);
    airCue("idle", "Daumen in die gedachte H-Startposition · " + target.recorded + " erfasst");
    refreshButtons();
  }

  async function loadAir() {
    const version = ++airRequest;
    state.air = null;
    refreshButtons();
    try {
      const target = await api("session", {mode: $("air-mode").value, role: $("air-role").value});
      if (version === airRequest) renderAir(target);
    } catch (error) {
      notice(error.message, true);
    }
  }

  function soundOnClick() {
    try {
      const ctx = new AudioContext();
      ctx.resume().catch(() => {});
      return {
        beep(freq) {
          if (ctx.state !== "running") return;
          const tone = ctx.createOscillator(), gain = ctx.createGain();
          tone.frequency.value = freq;
          gain.gain.setValueAtTime(.15, ctx.currentTime);
          gain.gain.exponentialRampToValueAtTime(.001, ctx.currentTime + .12);
          tone.connect(gain).connect(ctx.destination);
          tone.start();
          tone.stop(ctx.currentTime + .14);
        },
        close() { ctx.close().catch(() => {}); }
      };
    } catch {
      return {beep() {}, close() {}};
    }
  }
  $("air-record").addEventListener("click", async () => {
    if (!state.air || state.taking || state.live) return;
    const task = {sound: soundOnClick()}, target = state.air;
    state.taking = task;
    refreshButtons();
    try {
      const clock = await synchronize(null, 3);
      for (let seconds = 3; seconds > 0; seconds--) {
        if (state.taking !== task) return;
        airCue("lead", "Daumen auf H bereithalten · " + seconds);
        await wait(1000);
      }
      if (state.taking !== task) return;
      const start = performance.now();
      airCue("taking", "Jetzt · von H aus das Kürzel wischen");
      task.sound.beep(815);
      await wait(2600);
      if (state.taking !== task) return;
      const end = performance.now();
      task.sound.beep(420);
      airCue("idle", "Messfenster wird geprüft …");
      await wait(160);
      if (state.taking !== task) return;
      const result = await api("record", {session: target.session, take: id(), position: target.position,
        start_ms: start + clock.offset, end_ms: end + clock.offset, clock_error: clock.error});
      if (state.taking !== task) return;
      renderAir(result.target);
      notice("Wortbewegung gespeichert.");
      health();
    } catch (error) {
      if (state.taking === task) {
        airCue("idle", error.message);
        notice(error.message, true);
      }
    } finally {
      task.sound.close();
      if (state.taking === task) state.taking = null;
      refreshButtons();
    }
  });
  $("air-stop").addEventListener("click", () => {
    state.taking = null;
    airCue("idle", "Aufnahme abgebrochen.");
    refreshButtons();
  });
  $("air-mode").addEventListener("change", loadAir);
  $("air-role").addEventListener("change", loadAir);

  function showPredictions(options) {
    const nodes = options.map(option => {
      const button = element("button", option.word);
      button.type = "button";
      button.title = option.seen ? "Aus dem Wortmodell" : "Vorschlag aus der Buchstabenfolge";
      button.addEventListener("click", () => {
        writer.insert(option.word);
        $("predictions").replaceChildren();
      });
      return button;
    });
    $("predictions").replaceChildren(...nodes);
  }
  async function endListening(message) {
    const task = state.live;
    state.live = null;
    refreshButtons();
    $("listen-state").textContent = message;
    if (task?.id) {
      try { await api("listen-stop", {id: task.id}); } catch {}
    }
  }
  $("listen-start").addEventListener("click", async () => {
    if (state.live || state.taking) return;
    const task = {};
    state.live = task;
    refreshButtons();
    $("predictions").replaceChildren();
    $("listen-state").textContent = "Daumen auf H · zwei Sekunden ruhig halten …";
    try {
      await wait(2000);
      if (state.live !== task) return;
      task.id = (await api("listen", {})).id;
      if (state.live !== task) {
        await api("listen-stop", {id: task.id});
        return;
      }
      while (state.live === task) {
        const result = await api("live", {id: task.id, context: $("compose").value});
        if (state.live !== task) break;
        $("listen-state").textContent = result.waiting ? "Bereit · jedes Kürzel von H aus beginnen" : "Wortbewegung wird erfasst …";
        if (result.predictions.length) showPredictions(result.predictions.at(-1).options);
        await wait(180);
      }
    } catch (error) {
      if (state.live === task) endListening(error.message);
    }
  });
  $("listen-stop").addEventListener("click", () => endListening("Erkennung pausiert."));
  $("remember-text").addEventListener("click", async () => {
    const text = $("compose").value.trim();
    if (!text) return;
    try {
      await api("remember", {text});
      writer.refresh();
      notice("Für lokale Wortvorschläge gespeichert.");
    } catch (error) {
      notice(error.message, true);
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) return;
    if (state.taking) $("air-stop").click();
    if (state.live) endListening("Erkennung pausiert.");
  });
  pairing();
  loadAir();
  setInterval(() => { if (!document.hidden) health(); }, 2300);
})();
