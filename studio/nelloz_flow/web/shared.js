"use strict";

window.FlowUI = (() => {
  const $ = id => document.getElementById(id);
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const id = () => [...crypto.getRandomValues(new Uint8Array(16))]
    .map(byte => byte.toString(16).padStart(2, "0")).join("");
  function element(tag, text) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    return node;
  }
  async function api(route, payload, bearer = null) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 8000);
    const headers = {};
    if (bearer) headers.Authorization = "Bearer " + bearer;
    if (payload !== undefined) headers["Content-Type"] = "application/json";
    try {
      const response = await fetch("/api/" + route, {
        method: payload === undefined ? "GET" : "POST", headers,
        body: payload === undefined ? undefined : JSON.stringify(payload), signal: controller.signal,
      });
      const result = await response.json();
      if (!response.ok) {
        const error = new Error(result.error || "Die Anfrage ist fehlgeschlagen.");
        error.status = response.status;
        throw error;
      }
      return result;
    } finally {
      clearTimeout(timer);
    }
  }
  async function synchronize(bearer, measurements = 6) {
    let best;
    for (let i = 0; i < measurements; i++) {
      const before = performance.now();
      const probe = await api("clock", {}, bearer);
      const after = performance.now();
      const uncertainty = Math.max(0, (after - before - (probe.sent - probe.received)) / 2);
      const offset = (probe.received + probe.sent - before - after) / 2;
      if (!best || uncertainty < best.error) best = {offset, error: uncertainty, at: after};
    }
    if (best.error > 90) throw new Error("Die Verbindung zum PC schwankt. Versuche es im selben WLAN erneut.");
    return best;
  }
  function sentence(target, container) {
    let index = 0;
    container.replaceChildren(...target.sentence.split(/([a-zäöüß]+)/gi).filter(Boolean).map(part => {
      if (!/^[a-zäöüß]+$/i.test(part)) return document.createTextNode(part);
      const active = index >= target.word_index && index < target.word_index + (target.word_count || 1);
      const node = element(active ? "mark" : "span", part);
      if (index < target.word_index) node.dataset.done = "";
      index++;
      return node;
    }));
  }
  function showNotice(node, message, error = false) {
    node.textContent = message;
    node.dataset.error = String(error);
    node.hidden = !message;
  }
  function bandLabel(band) {
    if (band.live) return "sEMG live";
    return ({
      "studio-starting": "Studio startet …",
      adapter: "Adapter startet …",
      searching: "Band suchen · Taste halten",
      connecting: "Band verbindet sich …",
      "not-found": "Band nicht gefunden",
      "adapter-error": "Bluetooth-Start fehlgeschlagen",
      connection: "Verbindung unterbrochen",
    })[band.stage] || "Band getrennt";
  }
  function bindSuggestions(input, output, token = () => null) {
    let timer, revision = 0, first = null;
    function insert(word, replace = false) {
      const cursor = input.selectionStart ?? input.value.length;
      let before = input.value.slice(0, cursor);
      const after = input.value.slice(input.selectionEnd ?? cursor);
      if (replace) before = before.replace(/[a-zäöüß]+$/i, "");
      else if (before && !/\s$/.test(before)) before += " ";
      const sentenceStart = !before.trim() || /[.!?]\s*$/.test(before);
      const result = sentenceStart ? word[0].toUpperCase() + word.slice(1) : word;
      input.value = (before + result + " " + after).slice(0, input.maxLength);
      input.focus({preventScroll: true});
      const position = Math.min(input.value.length, before.length + result.length + 1);
      input.setSelectionRange(position, position);
      refresh();
    }
    function refresh() {
      clearTimeout(timer);
      const version = ++revision;
      first = null;
      timer = setTimeout(async () => {
        try {
          const text = input.value.slice(0, input.selectionStart ?? input.value.length);
          const response = await api("suggest", {text}, token());
          if (version !== revision) return;
          const items = response.words.map(candidate => {
            const button = element("button", candidate.word);
            button.type = "button";
            button.addEventListener("pointerdown", event => event.preventDefault());
            button.addEventListener("click", () => insert(candidate.word, candidate.replace));
            return button;
          });
          first = response.words[0] || null;
          if (response.continuation) {
            const button = element("button", response.continuation);
            button.className = "sentence-complete";
            button.type = "button";
            button.setAttribute("aria-label", "Satz ergänzen mit " + response.continuation);
            button.addEventListener("pointerdown", event => event.preventDefault());
            button.addEventListener("click", () => insert(response.continuation));
            items.push(button);
          }
          output.replaceChildren(...items);
        } catch {
          if (version === revision) output.replaceChildren();
        }
      }, 120);
    }
    input.addEventListener("input", refresh);
    input.addEventListener("focus", refresh);
    // Let Tab keep its normal focus order. Enter or a visible chip accepts a suggestion.
    input.addEventListener("keydown", event => {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && first) {
        event.preventDefault();
        insert(first.word, first.replace);
      }
    });
    return {insert, refresh};
  }
  async function connectBand(bearer, changed, stillWaiting) {
    let band = await api("band", {}, bearer);
    changed(band);
    const timeout = performance.now() + 125000;
    while (!band.live && stillWaiting() && performance.now() < timeout) {
      await wait(1100);
      if (!stillWaiting()) return;
      band = (await api("status", undefined, bearer)).band;
      if (["not-found", "adapter-error", "connection"].includes(band.stage))
        throw new Error(bandLabel(band) + ". Prüfe das Band und versuche es erneut.");
      if (band.stage === "idle") band = await api("band", {}, bearer);
      changed(band);
    }
    if (!band.live && stillWaiting()) throw new Error("Zeit für die Kopplung abgelaufen. Starte die Bandsuche erneut.");
  }
  function trainingCue(container, target, typed = "") {
    const spelling = target.anchor || target.spelling !== target.word ? target.spelling.toUpperCase() : target.word;
    const anchor = element("span", (target.anchor || "").toUpperCase());
    anchor.className = "cue-anchor";
    const complete = element("span", spelling.slice(0, typed.length));
    complete.className = "cue-complete";
    const pending = element("span", spelling.slice(typed.length));
    pending.className = "cue-required";
    container.replaceChildren(anchor, complete, pending);
  }
  return {$, api, bandLabel, bindSuggestions, connectBand, element, id, sentence, showNotice, synchronize, trainingCue, wait};
})();
