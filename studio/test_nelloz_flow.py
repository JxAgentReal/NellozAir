from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from nelloz_flow import model, prompts, signal
from nelloz_flow.service import Flow, KEYS, Listen


ORIGIN = 1700000000000


def samples(count, seed=2):
    rng = np.random.default_rng(seed)
    return (32768 + rng.normal(0, 15, (count, 8))).round().astype(np.uint16)


def frames(raw, origin=ORIGIN, first=0):
    return [(i + first, round((i + first) * 7812.5), round(origin + (i + first) * 7.8125 + 6 + i % 4),
             raw[i * 16:(i + 1) * 16].tolist()) for i in range(len(raw) // 16)]


class FixtureBand:
    def __init__(self):
        self.data = frames(samples(8 * 2048))

    def snapshot(self):
        return self.data

    def status(self):
        return {"live": True, "stage": "recording"}

    def start(self):
        return self.status()


def word_feature(word, seed):
    rng = np.random.default_rng(seed)
    means = {char: (ord(char) - 96) % 25 for char in word}
    out = [rng.normal(0, .03, (8, signal.FEATURES))]
    for ch in word:
        rows = rng.normal(0, .10, (9 + seed % 4, signal.FEATURES))
        idx = means[ch]
        rows[:, idx % signal.FEATURES] += 3.9
        rows[:, (idx + 7) % signal.FEATURES] -= 2.8
        out.extend([rows, rng.normal(0, .07, (3, signal.FEATURES))])
    return np.concatenate(out).astype(np.float32)


class FlowTests(unittest.TestCase):
    def test_device_clock_and_packet_gap(self):
        device = FixtureBand()
        result = signal.select_span(device.snapshot(), ORIGIN + 1400, ORIGIN + 6300)
        self.assertEqual(len(result.samples), round(4.9 * signal.BAND_HZ))
        self.assertEqual(result.samples.shape[1], 8)
        device.data.pop(320)
        with self.assertRaisesRegex(signal.SignalError, "Paketlücke"):
            signal.select_span(device.snapshot(), ORIGIN + 1400, ORIGIN + 6300)

    def test_ctc_repeated_letters_open_beam_and_gradient(self):
        path = " ha l lo welt "
        table = np.full((len(path), len(model.CHARS)), -5.)
        for i, char in enumerate(path):
            table[i, model.CHAR_IDS[char]] = 5
        logp = model.log_softmax(table)
        loss, grad = model.ctc_loss(logp, [model.CHAR_IDS[ch] for ch in "hallowelt"])
        self.assertTrue(np.isfinite(loss))
        self.assertLess(float(np.max(np.abs(grad.sum(axis=1)))), 1e-8)
        self.assertEqual(model.ctc_candidates(logp)[0], "hallowelt")

    def test_labelled_phone_modes_resume_and_separate_test(self):
        with TemporaryDirectory() as folder:
            flow = Flow(Path(folder), FixtureBand())
            invite, _ = flow.pairing.invitation()
            token = flow.pairing.claim(invite)
            with self.assertRaises(ValueError):
                flow.pairing.claim(invite)
            owner = flow.store.phone_owner(token)
            payloads = (("swipe", "train"), ("type", "train"), ("short", "train"), ("swipe", "test"))
            for i, (mode, role) in enumerate(payloads):
                target = flow.store.new_session(owner, mode, role)
                typed = target["spelling"]
                self.assertEqual(typed, prompts.abbreviation(target["word"]))
                self.assertLessEqual(len(typed), 4)
                self.assertEqual(target["anchor"], "h")
                path = target["anchor"] + typed
                when = ORIGIN + 1050 + i * 1500
                trace = [[*KEYS[char], j * 600 / max(1, len(path) - 1),
                          char if mode == "type" or j == 0 else None]
                         for j, char in enumerate(path)]
                if mode != "type" and len(trace) == 2:
                    x = (trace[0][0] + trace[1][0]) / 2
                    y = (trace[0][1] + trace[1][1]) / 2
                    trace.insert(1, [x, y, 64, None])
                command = {"session": target["session"], "take": uuid4().hex, "position": 0, "trace": trace,
                           "start_ms": when, "end_ms": when + 810, "clock_error": 4}
                with patch("nelloz_flow.signal.unix_ms", return_value=when + 1100):
                    wrong = [[*KEYS["g"], 0, "g"], *trace[1:]]
                    with self.assertRaisesRegex(ValueError, "Eingabe auf H"):
                        flow.record({**command, "trace": wrong}, owner)
                    written = flow.record(command, owner)
                    repeat = flow.record(command, owner)
                self.assertTrue(written["saved"])
                self.assertEqual(written["sample_count"], round(1.005 * signal.BAND_HZ))
                self.assertEqual(repeat["target"]["position"], 1)
                self.assertEqual(flow.store.new_session(owner, mode, role)["position"], 1)
            self.assertEqual(flow.store.summary()["train"], 3)
            self.assertEqual(flow.store.summary()["test"], 1)
            self.assertEqual(flow.store.summary(anchor_only=True)["train"], 3)
            self.assertEqual(len(list(flow.store.read_takes("train"))), 3)
            self.assertEqual(len(list(flow.store.read_takes("train", anchor_only=True))), 3)
            self.assertEqual(next(flow.store.read_takes("test"))[0]["word"], target["word"])

    def test_random_prompt_blocks_are_stable_and_distinct(self):
        for mode in prompts.MODES:
            first = prompts.random_prompts(mode, "train", 0, "fixed-test-id")
            self.assertEqual(sum(len(prompts.words(item)) for item in first), 20)
            self.assertEqual(first, prompts.random_prompts(mode, "train", 19, "fixed-test-id"))
            self.assertNotEqual(first, prompts.random_prompts(mode, "train", 20, "fixed-test-id"))
        for language in ("de", "en"):
            self.assertTrue(set(prompts.random_pool(language, "train")).isdisjoint(
                prompts.random_pool(language, "test")))

    def test_external_sentences_are_reserved_once_across_sessions(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            flow = Flow(path, FixtureBand())
            session = flow.store.new_session("first", "swipe", "train")
            flow.store.new_session("first", "type", "train")
            flow.store.new_session("other", "lex-en", "train")
            flow.store.new_session("other", "swipe", "test")
            reopened = Flow(path, FixtureBand())
            self.assertEqual(reopened.store.new_session("first", "swipe", "train"), session)
            with reopened.store.connect() as db:
                db.execute("UPDATE sessions SET position=20 WHERE id=?", (session["session"],))
            reopened.store.state(session["session"], "first")
            with reopened.store.connect() as db:
                rows = db.execute("SELECT normalized, sentence, source_id FROM shown_prompts").fetchall()
            self.assertEqual(10, len(rows))
            self.assertEqual(10, len({row["normalized"] for row in rows}))
            self.assertTrue(all(row["source_id"].isdigit() and len(prompts.words(row["sentence"])) == 5 for row in rows))

    def test_train_reload_and_context(self):
        words = ["hallo", "danke", "morgen", "hilfe"]
        learn = [model.Example(word, word, "swipe", str(seed // 4), word_feature(word, seed))
                 for seed in range(10) for word in words]
        tested = [model.Example(word, word, "air", "held-out", word_feature(word, 31)) for word in words]
        fitted = model.train(learn, epochs=13)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "flow.npz"
            fitted.save(path)
            loaded = model.FlowModel.load(path)
            report = model.evaluate(loaded, tested, prompts.Language())
            self.assertEqual(4, report["air"]["n"])
            self.assertGreaterEqual(report["seen"]["top1"], 3)
            self.assertEqual(40, loaded.info["examples"])
        language = prompts.Language()
        self.assertEqual(language.suggestions("Kannst du m")[0]["word"], "mir")
        self.assertEqual(language.suggestions("hl")[0]["word"], "hallo")
        self.assertEqual(language.continuation("es tut"), "mir leid")

    def test_live_segmenter_does_not_emit_for_quiet(self):
        band = FixtureBand()
        class FakeDecoder:
            def current(self):
                return self
            def decode(self, vectors, context, language):
                if len(vectors) < 12:
                    raise ValueError("Too short")
                return [{"word": "hallo", "confidence": .8, "seen": True}]

        flow = Listen(band, FakeDecoder(), prompts.Language)
        initial = samples(2048 * 3)
        band.data = frames(initial)
        with patch("nelloz_flow.signal.unix_ms", return_value=ORIGIN + 2880):
            listening = flow.arm()["id"]
        band.data += frames(samples(1024, 6), first=len(band.data))
        with patch("nelloz_flow.signal.unix_ms", return_value=ORIGIN + 3520):
            self.assertFalse(flow.poll(listening, "")["predictions"])
        burst = samples(1024, 8)
        burst[:, :4] = (32768 + np.sin(np.arange(len(burst))[:, None] * 1.5) * 1000).astype(np.uint16)
        band.data += frames(np.vstack((burst, samples(1536, 9))), first=len(band.data))
        with patch("nelloz_flow.signal.unix_ms", return_value=ORIGIN + 4780):
            result = flow.poll(listening, "")
            self.assertEqual(result["predictions"][0]["options"][0]["word"], "hallo")
            self.assertFalse(flow.poll(listening, "")["predictions"])
