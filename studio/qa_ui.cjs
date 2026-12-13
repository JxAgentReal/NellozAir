"use strict";
// Optional UI/HTTP regression. A small DOM substitute; no browser rendering.
const assert = require("node:assert/strict");
const {spawn, execFileSync} = require("node:child_process");
const {once} = require("node:events");
const {webcrypto} = require("node:crypto");
const {createInterface} = require("node:readline");
const vm = require("node:vm");
const path = require("node:path");

class Element {
  constructor() {
    this.listeners = {};
    this.children = [];
    this.files = [];
    this.dataset = {};
    this.classList = {toggle() {}};
    this.hidden = false;
    this.disabled = false;
    this.textContent = "";
    this.value = "";
  }
  addEventListener(name, handler) { this.listeners[name] = handler; }
  trigger(name) { return this.listeners[name]?.(); }
  click() {
    if (this.download) this.onDownload(this);
    return this.trigger("click");
  }
  setAttribute(key, value) { this[key] = value; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  createTHead() { return this.section(); }
  createTBody() { return this.section(); }
  section() {
    const child = new Element();
    this.append(child);
    return child;
  }
  insertRow() { return this.section(); }
  get text() { return this.textContent + this.children.map(child => child.text).join(" "); }
}

async function main(base, python, live = false) {
  const demo = live ? await (await fetch(base + "/api/demo", {
    method: "POST", headers: {"Content-Type": "application/json", Origin: base},
    body: JSON.stringify({all_fingers: true}),
  })).json() : null;
  const liveProfile = {source: "qa-live-test", synthetic: false, sample_hz: 2048,
    channels: Array.from({length: 8}, (_, i) => "CH" + (i + 1))};
  const existing = {session_id: "rechts-vorher", role: "train", profile: liveProfile};
  const counts = Object.fromEntries(["rest", "index", "middle", "ring", "little"].map(label => [label, 6]));
  const savedSessions = [];
  let trainRequest = null;
  let windowRequests = 0;
  let connected = false;
  const html = await (await fetch(base + "/")).text();
  const css = await fetch(base + "/ui.css");
  assert.equal(css.status, 200);
  const ids = Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)]
    .map(match => [match[1], new Element()]));
  const tabs = [...html.matchAll(/ data-tab="([^"]+)"/g)].map(match => {
    const element = new Element();
    element.dataset.tab = match[1];
    return element;
  });
  const downloads = new Map();
  let downloaded;
  let time = 0;
  let counter = 0;
  const timers = new Map();
  function advance(ms) {
    const target = time + ms;
    while (timers.size) {
      const [id, item] = [...timers].sort((a, b) => a[1].at - b[1].at)[0];
      if (item.at > target) break;
      time = item.at;
      timers.delete(id);
      item.callback();
    }
    time = target;
  }
  const script = await (await fetch(base + "/ui.js")).text();
  vm.runInNewContext(script, {
    document: {
      getElementById: id => ids[id],
      querySelectorAll: () => tabs,
      addEventListener() {},
      createElement: () => {
        const element = new Element();
        element.onDownload = link => { downloaded = downloads.get(link.href); };
        return element;
      },
    },
    Blob, TextDecoder,
    URL: {
      createObjectURL(blob) { const name = "local:" + downloads.size; downloads.set(name, blob); return name; },
      revokeObjectURL(name) { downloads.delete(name); }
    },
    Date: class extends Date {
      constructor() { super(1700000000000 + time); }
      static now() { return 1700000000000 + time; }
    },
    crypto: webcrypto,
    performance: {now: () => time},
    setTimeout(callback, delay) {
      const id = ++counter;
      timers.set(id, {callback, at: time + delay});
      return id;
    },
    clearTimeout(id) { timers.delete(id); },
    fetch(route, options = {}) {
      assert.match(route, /^\/api\//);
      if (live) {
        const reply = json => Promise.resolve({ok: true, json: async () => json});
        if (route === "/api/startup") return reply({live_capture: true, band_launcher: true,
          model: demo.model, sessions: [{data: existing, info: {id: existing.session_id, role: "train",
            profile: liveProfile, counts}}]});
        if (route === "/api/semg-status") return reply({live: connected, recorder: connected, profile: liveProfile});
        if (route === "/api/band-start") {
          connected = true;
          return reply({recorder: true});
        }
        if (route === "/api/semg-window") {
          const {start_ms} = JSON.parse(options.body);
          return reply({start_ms, profile: liveProfile, samples: [[++windowRequests]]});
        }
        if (route === "/api/save-session") {
          const {session} = JSON.parse(options.body);
          savedSessions.push(session);
          return reply({id: session.session_id, role: session.role, profile: liveProfile, counts});
        }
        if (route === "/api/train") {
          trainRequest = JSON.parse(options.body);
          return reply({...demo, model: {...demo.model, profile: liveProfile}});
        }
      }
      return fetch(base + route, {...options, headers: {...options.headers, Origin: base}});
    }
  }, {filename: "ui.js"});
  const node = id => ids[id];
  const click = id => node(id).click();
  const tab = name => tabs.find(item => item.dataset.tab === name).click();

  if (live) {
    const tick = () => new Promise(resolve => setImmediate(resolve));
    await tick();
    assert.equal(node("manual-training").open, false);
    assert.match(node("auto-progress").text, /1 von 3/);
    await click("auto-start");
    for (let i = 0; i < 650 && !trainRequest; i++) {
      advance(1500);
      await tick();
    }
    assert(trainRequest, "Das Programm hat das Training nicht automatisch ausgelöst.");
    assert.deepEqual(savedSessions.map(s => s.role), ["train", "train", "validation"]);
    assert.equal(windowRequests, 90);
    for (const session of savedSessions) {
      assert.equal(session.trials.length, 30);
      for (const label of Object.keys(counts))
        assert.equal(session.trials.filter(trial => trial.label === label).length, 6);
    }
    assert.deepEqual(trainRequest.sessions.map(s => s.role), ["train", "train", "train", "validation"]);
    assert(trainRequest.sessions.some(s => s.session_id === existing.session_id));
    assert.match(node("model-status").text, /Modell aktiv · qa-live-test/);
    assert.equal(node("guide-title").text, "Training abgeschlossen");
    console.log("Automatisches Live-Training: vorhandene Sitzung, zwei Trainingsblöcke, Validierung und Modellaktivierung.");
    return;
  }

  await click("demo");
  assert.match(node("model-status").text, /Demo-Modell aktiv/);
  click("save-model");
  const saved = await downloaded.text();
  assert.equal(JSON.parse(saved).format, "nelloz-gesture-v1");
  function file(name, bytes) {
    return {name, size: bytes.length, arrayBuffer: async () => Uint8Array.from(bytes).buffer};
  }
  node("model-file").files = [file("modell.json", Buffer.from("\ufeff" + saved, "utf16le"))];
  await node("model-file").trigger("change");
  assert.equal(node("feedback").text, "Modell geladen.");

  tab("test");
  await click("demo-test");
  assert.match(node("test-report").text, /38\/40/);
  assert.match(node("test-report").text, /Daumen an Kleinfinger/);
  assert.match(node("test-report").text, /Unsicher/);
  tab("practice");
  node("target").value = "middle";
  click("practice-start");
  advance(7100);
  assert.match(node("practice-text").text, /Fensterstart/);
  await click("demo-practice");
  assert.match(node("practice-result").text, /Ziel: Daumen an Mittelfinger/);

  tab("train");
  node("role").value = "test";
  node("reps").value = "6";
  click("start");
  assert.match(node("guide-step").text, /Bereit machen/);
  advance(3100);
  assert.match(node("guide-step").text, /Jetzt/);
  advance(2100);
  assert.match(node("guide-step").text, /Erholung/);
  assert.equal(node("retry").hidden, false);
  click("retry");
  assert.match(node("guide-text").text, /wiederholt/);
  advance(5800);
  assert.match(node("guide-step").text, /Jetzt/);
  tab("test");
  assert.equal(node("guide-title").text, "Aufnahme pausiert");
  advance(5000);
  tab("train");
  const sessionIdBefore = node("session-id").text;
  click("resume");
  advance(80050);
  assert.equal(node("session-id").text, sessionIdBefore);
  for (let i = 0; i < 2; i++) {
    assert.equal(node("resume").hidden, false);
    click("resume");
    advance(80050);
  }
  assert.equal(node("guide-title").text, "Plan vollständig");
  click("plan");
  const plan = JSON.parse(await downloaded.text());
  assert.equal(plan.role, "test");
  assert(plan.trials[0].window_start_ms >= 1700000019650);
  const labels = ["rest", "index", "middle", "ring", "little"];
  for (let offset = 0; offset < plan.trials.length; offset += 10)
    for (const label of labels)
      assert.equal(plan.trials.slice(offset, offset + 10).filter(row => row.label === label).length, 2);
  for (const label of labels)
    assert.equal(plan.trials.filter(row => row.label === label).length, 6);
  assert(plan.trials.every((row, index) =>
    index === 0 || row.window_start_ms - plan.trials[index - 1].window_start_ms >= 6800));
  click("start");
  tab("test");
  assert.equal(node("guide-title").text, "Aufnahme pausiert");
  tab("train");
  click("stop");
  assert.equal(node("guide-title").text, "Sitzung abgebrochen");
  assert(node("plan").disabled);

  // Exercise the external-file UI using isolated generated fixtures that mimic a
  // documented source. The shipped demo and its profile remain synthetic.
  const fixtures = JSON.parse(execFileSync(python, ["-B", "-c", `
import studio_model as m, json
sessions = [m.demo_session(i, 'train' if i < 3 else 'validation' if i == 3 else 'test')
            for i in range(5)]
for item in sessions:
    item['profile'].update(source='qa-simulated-import', synthetic=False)
print(json.dumps(sessions))
`], {cwd: __dirname, encoding: "utf-8"}));
  const asFile = data => {
    return file(data.session_id + ".json", Buffer.from(JSON.stringify(data)));
  };
  tab("train");
  node("sessions").files = fixtures.slice(0, 4).map(asFile);
  await node("sessions").trigger("change");
  assert.equal(node("session-list").children.length, 4);
  assert.equal(node("fit").disabled, false);
  node("session-list").children[0].children[1].click();
  assert.equal(node("session-list").children.length, 3);
  assert.equal(node("fit").disabled, true);
  node("sessions").files = [asFile(fixtures[0])];
  await node("sessions").trigger("change");
  assert.equal(node("fit").disabled, false);
  await click("fit");
  assert.match(node("model-status").text, /qa-simulated-import/);
  tab("test");
  node("test-file").files = [asFile(fixtures[4])];
  node("test-file").trigger("change");
  assert.equal(node("run-test").disabled, false);
  await click("run-test");
  assert.match(node("test-report").text, /22\/24/);
  node("test-file").files = [asFile({...fixtures[0], role: "test"})];
  node("test-file").trigger("change");
  assert.equal(node("test-report").hidden, true);
  await click("run-test");
  assert.match(node("feedback").text, /bereits für Training/);
  console.log("UI/HTTP-E2E OK: Online-freier Demoablauf, Modell-JSON, Test, Übung, Aufnahmeplan und externer Datei-Import.");
}

(async () => {
  const project = __dirname;
  const python = process.env.NELLOZ_TEST_PYTHON || "python3";
  const child = spawn(python, ["-B", path.join(project, "studio.py"), "--no-browser"],
                      {stdio: ["ignore", "pipe", "inherit"]});
  const lines = createInterface({input: child.stdout});
  try {
    const [base] = await once(lines, "line");
    await main(base, python);
    await main(base, python, true);
  } finally {
    child.kill();
    lines.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
