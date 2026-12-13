"use strict";

// Fast DOM/HTTP regression for the actual Pocket frontend. No gesture data is written.
const assert = require("node:assert/strict");
const vm = require("node:vm");

class Element {
  constructor(textContent = "") {
    this.textContent = textContent;
    this.value = "";
    this.dataset = {};
    this.attributes = new Map();
    this.handlers = new Map();
    this.children = [];
  }
  addEventListener(name, callback) { this.handlers.set(name, callback); }
  trigger(name) { return this.handlers.get(name)?.(); }
  setAttribute(name, value) { this.attributes.set(name, value); }
  removeAttribute(name) { this.attributes.delete(name); }
  toggleAttribute(name, set) { if (set) this.setAttribute(name, ""); else this.removeAttribute(name); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
}

async function main() {
  const origin = process.argv[2] || "http://127.0.0.1:53277";
  const html = await (await fetch(origin + "/pocket")).text();
  assert.match(html, /value="long">100 Textwörter/);
  const ids = Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(([, id]) => [id, new Element()]));
  const fingers = [...html.matchAll(/data-mark="([0-3])"/g)].map(([, mark]) => Object.assign(new Element(), {dataset: {mark}}));
  const tabs = [...html.matchAll(/data-page="(\w+)"/g)].map(([, page]) => Object.assign(new Element(), {dataset: {page}}));
  const reference = new Element();
  const tones = [];
  let time = 25;
  let mockTextRhythm = 0;
  let mockOneText = false;
  let mockShortRhythm = false;
  let mockQuiet = false;
  let mockMixedRhythm = "";
  let mixedFits = 0;
  class AudioContext {
    currentTime = 0;
    state = "running";
    destination = {};
    async resume() {}
    async close() {}
    createOscillator() {
      return {frequency: {}, connect(gain) { return gain; }, stop() {}, start() { tones.push(this.frequency.value); }};
    }
    createGain() {
      return {connect() {}, gain: {setValueAtTime() {}, exponentialRampToValueAtTime() {}}};
    }
  }
  Object.assign(ids.language, {value: "de"});
  Object.assign(ids.material, {value: "sprint"});
  Object.assign(ids["learn-input"], {value: "keys"});
  Object.assign(ids["write-input"], {value: "keys"});
  Object.assign(ids["write-book"], {value: "sprint"});
  ids.fingerboard.querySelectorAll = () => fingers;
  ids.learn.querySelector = () => reference;
  let latestLesson;
  let statusReady;
  const firstStatus = new Promise(resolve => { statusReady = resolve; });
  async function api(route, payload) {
    if (mockOneText && route === "pocket-rhythm-start") {
      assert.deepEqual(Object.fromEntries(Object.entries(payload)),
        {posture: "tasche-sitzend", pattern: "one-pilot-phrase-de-50", interval: 300});
      const pilot = ["rest", "index", "rest", "index", "rest", "index", "rest", "rest"];
      const phrase = ["index", "index", "rest", "index", "rest", "rest", "rest"];
      const cues = [...pilot, ...phrase, ...phrase];
      return {id: "ui-one-text", start_ms: time + 3250, duration_ms: (cues.length - 1) * 300, interval: 300,
        cues, phrases: ["das weiß ich noch nicht", "ich brauche noch zeit"], expected_words: 50, pilot_count: 8, phrase_beats: 7};
    }
    if (mockOneText && route === "pocket-rhythm-finish") {
      assert.equal(payload.id, "ui-one-text");
      const text = {correct_text_words_per_minute: 80.4, corrected_standard_wpm: 104.1,
        word_error_rate: .23, incorrect_phrases: 4, rejected_phrases: 1, written: "ich brauche noch zeit"};
      return {expected_words: 50, scores: {direct_meta_personal: {text,
        text_with_pilot: {...text, correct_text_words_per_minute: 102.2, including_calibration_wpm: 92.4},
        text_with_pilot_confirmed: {...text, correct_text_words_per_minute: 96.0, including_calibration_wpm: 87.2}}}};
    }
    if (mockTextRhythm && route === "pocket-rhythm-start") {
      const short = mockTextRhythm === 50;
      const interval = short ? 400 : 300;
      const finger = short ? "middle" : "ring";
      const guided = short && !!ids["rhythm-guide"].checked;
      assert.deepEqual(Object.fromEntries(Object.entries(payload)),
        {posture: "tasche-sitzend", pattern: guided ? "guided-phrase-de-50" : short ? "phrase-de-50" : "ring-phrase-de-100", interval});
      return {id: "ui-fixture", start_ms: time + 3250, duration_ms: 7 * interval, interval,
        cues: ["index", finger, "rest", finger, finger, "rest", finger, finger],
        phrases: ["das weiß ich noch nicht", "ich brauche noch zeit"], expected_words: mockTextRhythm, guided};
    }
    if (mockTextRhythm && route === "pocket-rhythm-finish") {
      assert.equal(payload.id, "ui-fixture");
      return {expected_words: mockTextRhythm, guided: mockTextRhythm === 50 && !!ids["rhythm-guide"].checked,
        scores: {direct_meta: {text: {correct_text_words_per_minute: 98.2,
        corrected_standard_wpm: 104.1, word_error_rate: .13, incorrect_phrases: 4, rejected_phrases: 1,
        written: "ich brauche noch zeit"}}}};
    }
    if (mockShortRhythm && route === "pocket-rhythm-start") {
      assert.equal(payload.interval, 600);
      return {id: "ui-short", start_ms: time + 3250, duration_ms: 1800, interval: 600, phrase: "ich brauche noch zeit",
        cues: ["index", "ring", "rest", "ring"]};
    }
    if (mockShortRhythm && route === "pocket-rhythm-finish") {
      assert.equal(payload.id, "ui-short");
      return {beats_per_second: 5 / 3, scores: {direct_ring: {correct: 1, wrong: 1, missed: 1, extra: 0, rest_clean: 1,
        attempts: [{expected: "index", observed: "ring", extras: 0}, {expected: "ring", observed: null, extras: 0},
          {expected: "rest", observed: null, extras: 0}, {expected: "ring", observed: "ring", extras: 0}]}}};
    }
    if (mockQuiet && route === "pocket-rhythm-start") {
      assert.deepEqual(Object.fromEntries(Object.entries(payload)),
        {posture: "tasche-gehend", pattern: "quiet", interval: 600});
      return {id: "ui-quiet", start_ms: time + 3250, duration_ms: 20000, interval: 600, cues: []};
    }
    if (mockQuiet && route === "pocket-rhythm-finish") {
      assert.equal(payload.id, "ui-quiet");
      return {quiet_seconds: 20, scores: {direct_meta: {extra: 3, rejected: 0,
        phrase_false_activations: {four_slow: {maximum_phrases: 1}, four_fast: {maximum_phrases: 0},
          seven_corrected: {maximum_phrases: 2}, seven_exact: {maximum_phrases: 0}}}}};
    }
    if (mockMixedRhythm && route === "pocket-rhythm-start") {
      assert.equal(payload.pattern, mockMixedRhythm);
      return {id: "ui-mixed", start_ms: time + 3250, duration_ms: 1200, interval: 600, phrase: null,
        cues: ["index", "rest", "middle"]};
    }
    if (mockMixedRhythm && route === "pocket-rhythm-finish") {
      assert.equal(payload.id, "ui-mixed");
      return {beats_per_second: 5 / 3, scores: {direct_meta: {correct: 2, wrong: 0, missed: 0, extra: 0, rest_clean: 1}}};
    }
    if (mockMixedRhythm && route === "pocket-fit-transitions") {
      assert.equal(payload.posture, "tasche-sitzend");
      mixedFits++;
      return {started: true};
    }
    assert.ok(!["pocket-arm", "pocket-take", "pocket-round", "pocket-rhythm-start", "pocket-rhythm-finish",
      "pocket-fit-transitions"].includes(route));
    const response = await fetch(origin + "/api/" + route, {
      method: "POST", headers: {Origin: origin, "Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok) throw Error(result.error);
    if (route === "pocket-lesson") latestLesson = result;
    if (route === "pocket-status") statusReady(result);
    return result;
  }
  const script = await (await fetch(origin + "/pocket.js")).text();
  vm.runInNewContext(script, {
    AudioContext,
    window: {AudioContext, FlowUI: {$: id => ids[id], api, bandLabel: () => "Bandstatus",
      element: (_, text) => new Element(text), synchronize: async () => ({offset: 0}), wait: async ms => { time += ms; }}},
    document: {querySelectorAll: () => tabs, addEventListener() {}}, setTimeout, clearTimeout,
    setInterval() {}, performance: {now: () => time},
  });
  const status = await firstStatus;
  await new Promise(setImmediate);
  if (status.direct_meta_sprint) assert.equal(ids["band-detector"].value,
    status.direct_meta_personal_sprint ? "direct_meta_personal_125ms" : "direct_meta_125ms");
  if (status.direct_meta_personal_sprint) assert.equal(ids["switch-meta-detector"].disabled, false);
  await ids["start-learn"].trigger("click");
  assert.equal(latestLesson.steps.length, 5);
  assert.ok(latestLesson.steps.every(step => /^[01]+$/.test(step.code)));
  assert.equal(ids.prompt.textContent, latestLesson.text);
  fingers[2].trigger("click");
  assert.match(ids["exercise-state"].textContent, /Wiederhole/);
  for (const step of latestLesson.steps) for (const mark of step.code) fingers[Number(mark)].trigger("click");
  assert.match(ids["exercise-state"].textContent, /Runde fertig/);
  assert.equal(ids["metric-source"].textContent, "Tasten");
  const expected = latestLesson.steps.reduce((sum, step) => sum + step.code.length, 0);
  assert.equal(ids["metric-accuracy"].textContent, expected + "/" + (expected + 1));
  const phrase = latestLesson.steps[0];
  const novelWord = "Goẞlar";
  ids.material.value = "sprint-own";
  ids["custom-word"].value = novelWord;
  await ids["start-learn"].trigger("click");
  assert.equal(ids.prompt.textContent, novelWord);
  assert.equal(ids.chunk.textContent, "Buchstabieren starten");
  for (const step of latestLesson.steps) {
    assert.equal(ids.chunk.textContent, step.text);
    for (const mark of step.code) fingers[Number(mark)].trigger("click");
  }
  assert.match(ids["exercise-state"].textContent, /Runde fertig · 1 Wort/);
  tabs.find(tab => tab.dataset.page === "write").trigger("click");
  await ids["start-write"].trigger("click");
  for (const mark of phrase.code) fingers[Number(mark)].trigger("click");
  assert.equal(ids.transcript.value, phrase.text);
  const spell = latestLesson.steps.map(step => step.code).join("");
  for (const mark of spell + phrase.code) fingers[Number(mark)].trigger("click");
  assert.equal(ids.transcript.value, phrase.text + " " + novelWord + " " + phrase.text);
  await ids.stop.trigger("click");
  tabs.find(tab => tab.dataset.page === "rhythm").trigger("click");
  Object.assign(ids["rhythm-language"], {value: "de"});
  Object.assign(ids["rhythm-pattern"], {value: "phrases"});
  Object.assign(ids["rhythm-interval"], {value: "400"});
  Object.assign(ids["rhythm-pair"], {value: "middle"});
  await ids["rhythm-pattern"].trigger("change");
  assert.equal(ids["rhythm-phrase"].children.length, 6);
  assert.equal(ids["rhythm-preview"].children.length, 4);
  await ids["preview-rhythm"].trigger("click");
  assert.equal(ids["rhythm-phrase-text"].textContent, ids["rhythm-phrase"].children[0].textContent);
  assert.equal(ids["rhythm-cue"].textContent, "Probelauf fertig");
  assert.equal(ids["rhythm-codes"].children.length, 12);
  assert.equal(tones.length, 14);
  assert.equal(tones.filter(tone => tone === 460).length, 3);
  ids["rhythm-pair"].value = "ring";
  ids["rhythm-pair"].trigger("change");
  assert.ok(ids["rhythm-preview"].children.some(beat => beat.textContent === "Ring"));
  await ids["preview-rhythm"].trigger("click");
  assert.ok(ids["rhythm-codes"].children.some(beat => beat.textContent === "Ring"));
  assert.ok(ids["rhythm-codes"].children.every(beat => beat.textContent !== "Mitte"));
  ids["rhythm-pattern"].value = "clocked-text";
  ids["rhythm-posture"].value = "tasche-sitzend";
  await ids["rhythm-pattern"].trigger("change");
  assert.equal(ids["rhythm-interval"].value, "300");
  assert.equal(ids["rhythm-interval"].disabled, true);
  assert.equal(ids["rhythm-single-phrase"].hidden, true);
  mockTextRhythm = 100; // Exercise the score UI without creating any session in the real capture database.
  await ids["start-rhythm"].trigger("click");
  assert.equal(ids["rhythm-codes"].hidden, true);
  assert.match(ids["rhythm-results"].children[0].textContent, /98.2 korrekte Textwörter\/min/);
  assert.match(ids["rhythm-results"].children[1].children[1].textContent, /ich brauche noch zeit/);
  ids["rhythm-pattern"].value = "clocked-text-short";
  ids["rhythm-pair"].value = "middle";
  await ids["rhythm-pattern"].trigger("change");
  assert.equal(ids["rhythm-interval"].value, "400");
  assert.equal(ids["rhythm-interval"].disabled, true);
  assert.match(ids["rhythm-instructions"].textContent, /Pausen der Fingerfolge/);
  mockTextRhythm = 50;
  await ids["start-rhythm"].trigger("click");
  assert.equal(ids["rhythm-codes"].hidden, true);
  assert.match(ids["rhythm-state"].textContent, /50 vorgegebene Wörter · 2,5 Taktschläge/);
  assert.equal(ids["rhythm-guide-row"].hidden, false);
  ids["rhythm-guide"].checked = true;
  ids["rhythm-guide"].trigger("change");
  assert.match(ids["rhythm-instructions"].textContent, /vier Feldern/);
  await ids["start-rhythm"].trigger("click");
  assert.equal(ids["rhythm-codes"].hidden, false);
  assert.deepEqual(ids["rhythm-codes"].children.map(chip => chip.textContent), ["Mitte", "Pause", "Mitte", "Mitte"]);
  assert.match(ids["rhythm-state"].textContent, /mit Fingeranzeige/);
  ids["rhythm-pair"].value = "ring";
  ids["rhythm-pattern"].value = "clocked";
  await ids["rhythm-pattern"].trigger("change");
  assert.equal(ids["rhythm-guide-row"].hidden, true);
  assert.equal(ids["rhythm-interval"].value, "400");
  mockTextRhythm = 0;
  mockShortRhythm = true;
  ids["rhythm-pattern"].value = "phrases";
  ids["rhythm-interval"].value = "600";
  await ids["rhythm-pattern"].trigger("change");
  await ids["start-rhythm"].trigger("click");
  const feedback = ids["rhythm-results"].children[1];
  assert.match(feedback.children[0].textContent, /Abweichungen je Takt/);
  assert.equal(feedback.children[1].children.length, 2);
  assert.match(feedback.children[1].children[0].textContent, /Zeigefinger erwartet, Ringfinger erkannt/);
  mockShortRhythm = false;
  mockQuiet = true;
  ids["rhythm-pattern"].value = "quiet";
  ids["rhythm-posture"].value = "tasche-gehend";
  await ids["rhythm-pattern"].trigger("change");
  assert.equal(ids["rhythm-interval"].disabled, true);
  assert.equal(ids["rhythm-interval-row"].hidden, true);
  assert.match(ids["rhythm-instructions"].textContent, /gewählten Haltung/);
  await ids["start-rhythm"].trigger("click");
  assert.match(ids["rhythm-results"].children[1].textContent, /1 im Vierertakt bei 2,5/);
  assert.match(ids["rhythm-results"].children[1].textContent, /2 im Siebentakt mit Korrektur/);
  assert.match(ids["rhythm-state"].textContent, /vier Taktstarts/);
  mockQuiet = false;
  ids["rhythm-posture"].value = "tasche-sitzend";
  mockMixedRhythm = "transitions";
  ids["rhythm-pattern"].value = mockMixedRhythm;
  await ids["rhythm-pattern"].trigger("change");
  await ids["start-rhythm"].trigger("click");
  assert.equal(mixedFits, 1);
  mockMixedRhythm = "";
  ids["rhythm-pattern"].value = "one-phrases";
  await ids["rhythm-pattern"].trigger("change");
  assert.equal(ids["rhythm-pair-row"].hidden, true);
  assert.equal(ids["rhythm-preview"].children.length, 7);
  await ids["preview-rhythm"].trigger("click");
  assert.equal(ids["rhythm-codes"].children.length, 29);
  assert.equal(ids["rhythm-codes"].children.filter(beat => beat.textContent === "Zeige").length, 12);
  mockOneText = true;
  ids["rhythm-pattern"].value = "one-text";
  await ids["rhythm-pattern"].trigger("change");
  assert.equal(ids["rhythm-pair-row"].hidden, true);
  await ids["start-rhythm"].trigger("click");
  assert.match(ids["rhythm-state"].textContent, /50 vorgegebene Wörter/);
  assert.match(ids["rhythm-results"].children[2].textContent, /102.2 korrekte Textwörter\/min/);
  assert.match(ids["rhythm-results"].children[2].textContent, /92.4 Textwörter\/min inklusive Kalibrierung/);
  assert.match(ids["rhythm-results"].children[4].textContent, /Mit Taktkalibrierung und Bestätigung/);
  assert.match(ids["rhythm-results"].children[4].textContent, /96.0 korrekte Textwörter\/min/);
  mockOneText = false;
  mockMixedRhythm = "transitions-check";
  ids["rhythm-pattern"].value = mockMixedRhythm;
  await ids["rhythm-pattern"].trigger("change");
  await ids["start-rhythm"].trigger("click");
  assert.equal(mixedFits, 1);
  console.log("Pocket: sprint lessons, an original word, an offline clocked phrase and the paced test UI passed.");
}

main().catch(error => { console.error(error); process.exitCode = 1; });
