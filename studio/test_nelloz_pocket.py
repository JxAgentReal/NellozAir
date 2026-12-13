from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from nelloz_flow import pocket, pocket_code, pocket_one_finger, pocket_rhythm, signal
from nelloz_flow.pocket_checked import PAUSE_MS, checked_book
from nelloz_flow.pocket_checked_bench import audit
from nelloz_flow.pocket_clocked import CLOCKED_CODES, STEP_MS, SYMBOLS, beat_likelihoods, phrase_entries, rank_phrases
from nelloz_flow.pocket_clocked_bench import ERASURE, distance_audit, judge, protocols
from nelloz_flow.pocket_decoder import decode_events
from nelloz_flow.pocket_event_signal import CONTEXT, DELAY, EventFilter
from test_nelloz_flow import FixtureBand, ORIGIN, frames, samples


class FixtureModel:
    def __init__(self, path):
        pass

    def classify(self, raw):
        spread = np.ptp(raw.astype(np.int32), axis=0)
        name = "index" if spread[:4].max() > spread[4:].max() else "middle"
        return {"label": name, "score": .92, "margin": .72}

    def classify_windows(self, raws):
        return self.classify(np.concatenate(raws))


class FixtureEvents:
    def __init__(self, path):
        self.outputs = 4 if isinstance(path, Path) and "foreign" in path.name else 3

    def streaming(self):
        return self

    def push(self, envelope):
        winner = int(envelope[:8].argmax())
        label = 0 if envelope[winner] < .8 else 1 + (winner >= 4)
        return np.where(np.arange(self.outputs) == label, .99, .01 / (self.outputs - 1))


class PocketTests(unittest.TestCase):
    def test_one_finger_code_corrects_each_single_error_and_rejects_silence(self):
        codes = np.array(pocket_one_finger.CODES)
        first = codes[:-1]
        self.assertTrue(np.all(codes.sum(axis=1) == 3))
        matrix = (codes[:, None] != codes).sum(axis=-1)
        self.assertTrue(np.all(matrix[np.triu_indices(len(codes), 1)] == 4))
        np.testing.assert_array_equal(pocket_one_finger.decode(first), list(range(len(first))))
        for i in range(len(first)):
            for position in range(first.shape[1]):
                wrong = first[i].copy()
                wrong[position] = 1 - wrong[position]
                self.assertEqual(pocket_one_finger.decode(wrong), i)
                self.assertEqual(pocket_one_finger.decode(wrong, exact=True), -1)
        self.assertEqual(pocket_one_finger.decode(codes[-1]), -1)
        self.assertEqual(pocket_one_finger.decode(np.zeros(7)), -1)

    def test_one_finger_practice_can_score_three_repetitions_with_one_missed_beat(self):
        pattern = pocket_one_finger.catalog("de", pilot=False)[2]["pattern"]
        expected, _ = pocket_rhythm.plan(pattern)
        self.assertEqual((len(expected), expected.count("index")), (21, 9))
        stamps = [800 + i * 300 for i in range(len(expected))]
        trace = np.full((500, 2), .01)
        miss = expected.index("index")
        for i, cue in enumerate(expected):
            if cue == "index" and i != miss:
                center = round((stamps[i] + pocket_rhythm.TARGET_TAP_OFFSET_MS) / STEP_MS) + DELAY
                trace[center - 1:center + 2, 0] = .98
        score = pocket_rhythm.score_one_finger(expected, stamps, trace, 0)
        self.assertEqual({key: score[key] for key in ("blocks", "correct", "wrong", "rejected", "exact")},
                         {"blocks": 3, "correct": 3, "wrong": 0, "rejected": 0, "exact": 2})
        self.assertEqual(score["candidates"], [{"selected": 2}] * 3)

    def test_one_finger_pilot_uses_only_the_cued_calibration(self):
        prefix = pocket_one_finger.PILOT
        pattern = pocket_one_finger.catalog("de")[0]["pattern"]
        expected, _ = pocket_rhythm.plan(pattern)
        self.assertEqual(expected[:len(prefix)], prefix)
        self.assertEqual(expected[len(prefix):].count("index"), 9)
        stamps = [800 + i * 300 for i in range(len(expected))]
        trace = np.full((700, 2), .01)
        for i, wanted in enumerate(expected):
            if wanted == "index":
                at = round((stamps[i] + 175) / STEP_MS) + DELAY
                trace[at - 1:at + 2, 0] = .90
        calibration = pocket_rhythm.calibrate_one_finger_pilot(stamps[:len(prefix)], trace, 0)
        self.assertIsNotNone(calibration)
        self.assertEqual(calibration["contacts"], 3)
        score = pocket_rhythm.score_one_finger(expected[len(prefix):], stamps[len(prefix):], trace, 0,
                                              offset=calibration["offset_ms"], threshold=calibration["threshold"])
        self.assertEqual(score["exact"], 3)
        self.assertIsNone(pocket_rhythm.calibrate_one_finger_pilot(stamps[:len(prefix)], np.ones_like(trace), 0))

    def test_siebentakt_text_prompt_contains_exactly_fifty_words(self):
        for language in ("de", "en"):
            pattern = f"one-pilot-phrase-{language}-50"
            for ident in range(10):
                cues, phrase, blocks = pocket_rhythm.scheduled(pattern, str(ident))
                lead = len(pocket_one_finger.PILOT)
                self.assertIsNone(phrase)
                self.assertEqual(cues[:lead], pocket_one_finger.PILOT)
                self.assertEqual(len(cues), lead + 7 * len(blocks))
                self.assertLessEqual(len(blocks), 12)
                self.assertEqual(sum(len(pocket_code.words(entry["text"])) for entry in blocks), 50)
                self.assertTrue(all(left != right for left, right in zip(blocks, blocks[1:])))

    def test_siebentakt_text_scores_confirmation_on_the_same_recording(self):
        with TemporaryDirectory() as path:
            device = FixtureBand()
            lab = pocket.PocketLab(Path(path), device)
            for name in ("pocket-direct-meta-personal-sprint.npz", "benchmark-model-index-and-wrist.npz"):
                (Path(path) / name).write_bytes(name.encode())
            with patch.object(signal, "unix_ms", return_value=ORIGIN + 1600):
                plan = lab.rhythm_start("tasche-sitzend", "one-pilot-phrase-de-50", 300)
            raw = samples(2048 * 35)
            taper = np.arange(245)
            pulse = 1100 * np.hanning(len(taper)) * np.sin(taper * 1.31)
            for i, label in enumerate(plan["cues"]):
                if label == "index":
                    start = round((plan["start_ms"] - ORIGIN + 60 + plan["interval"] * i) * 2.048)
                    raw[start:start + len(pulse), :3] = (32768 + pulse[:, None]).astype(np.uint16)
            device.data = frames(raw)[-4096:]
            now = plan["start_ms"] + plan["duration_ms"] + 900
            with patch.object(signal, "unix_ms", return_value=now), patch.object(pocket, "EventWeights", FixtureEvents):
                result = lab.rhythm_finish(plan["id"])
                self.assertEqual(lab.rhythm_finish(plan["id"]), result)
            self.assertEqual(len(result["model_hashes"]["index_support"]), 64)
            score = result["scores"]["direct_meta_personal"]
            self.assertGreater(score["text"]["correct_words"], 0)
            self.assertEqual(score["text_confirmed"], score["text"])
            self.assertEqual(score["text_with_pilot_confirmed"], score["text_with_pilot"])

    def test_requiring_a_second_model_cannot_create_a_phrase(self):
        support = np.array(pocket_one_finger.CODES[:3], dtype=float)
        support[1] = 0
        selected = np.array([0, 1, -1])
        np.testing.assert_array_equal(pocket_one_finger.confirm(selected, support), [0, -1, -1])

    def test_sprint_codes_are_prefix_free_and_use_two_fingers(self):
        codes = sorted(pocket_code.sprint_book("de").values())
        self.assertEqual(len(codes), 34)
        self.assertTrue(all(set(code) <= {"0", "1"} for code in codes))
        self.assertFalse(any(b.startswith(a) for a, b in zip(codes, codes[1:])))
        task = pocket.lesson("de", "sprint")
        self.assertEqual(len(task["steps"]), 5)
        self.assertEqual(pocket_code.words(task["text"]),
                         [word for step in task["steps"] for word in step["text"].split()])

    def test_sprint_can_spell_an_unseen_word_and_reenter_phrase_mode(self):
        codes = pocket_code.sprint_book("de")
        literal = pocket_code.sprint_letters()
        self.assertEqual(set(literal), set(pocket_code.LITERAL))
        ordered = sorted(literal.values())
        self.assertFalse(any(b.startswith(a) for a, b in zip(ordered, ordered[1:])))
        word = "Überraschungsbesuch"
        task = pocket.lesson("de", "sprint-own", word)
        sequence = "".join(step["code"] for step in task["steps"])
        self.assertEqual(sequence, codes["<literal>"] + literal["<shift>"] + literal["ü"] +
                         "".join(literal[char] for char in word[1:]) + literal[" "])
        self.assertEqual(task["text"], word)
        self.assertEqual([step["text"] for step in task["steps"][1:-1]], list(word))
        self.assertEqual(sum(step["words"] for step in task["steps"]), 1)
        mixed = codes["ich bin unterwegs"] + sequence + codes["bis später"]
        events = [{"label": pocket_code.LABELS[int(mark)]} for mark in mixed]
        self.assertEqual(decode_events(events, "de", True), f"ich bin unterwegs {word} bis später")
        for entered, expected in (("Groẞ", "Groẞ"), ("U\u0308berraschung", "Überraschung"), ("O’Neill", "O'Neill")):
            custom = pocket.lesson("de", "sprint-own", entered)
            events = [{"label": pocket_code.LABELS[int(mark)]} for step in custom["steps"] for mark in step["code"]]
            self.assertEqual(decode_events(events, "de", True), expected)

    def test_clocked_phrase_codes_correct_single_errors_and_reject_silence(self):
        for protocol in protocols().values():
            self.assertEqual(distance_audit(protocol), protocol.distance)
            self.assertIsNone(judge((0,) * len(protocol.codes[0]), protocol))
            for expected, block in enumerate(protocol.codes):
                self.assertEqual(judge(block, protocol, exact=True), expected)
                for position, mark in enumerate(block):
                    for replacement in (ERASURE, *((1, 2) if protocol.binary else (0, 1, 2))):
                        if replacement == mark:
                            continue
                        altered = (*block[:position], replacement, *block[position + 1:])
                        self.assertEqual(judge(altered, protocol), expected)
                        self.assertIsNone(judge(altered, protocol, exact=True))

    def test_dense_phrase_ranking_distinguishes_all_clocked_codes_and_idle(self):
        examples = np.asarray((*CLOCKED_CODES, (0, 0, 0, 0)))
        scores = np.full((len(examples), 4, 5, 2), .01)
        for channel in (1, 2):
            scores[:, :, 2, channel - 1] = np.where(examples == channel, .98, .01)
        selected, confidence, support = rank_phrases(beat_likelihoods(scores))
        np.testing.assert_array_equal(selected, np.arange(len(examples)))
        self.assertTrue(np.all(confidence > .99))
        self.assertTrue(np.all(support > .95))

    def test_clocked_rhythm_uses_dense_scores_without_writing_text(self):
        desired = (*CLOCKED_CODES[0], *CLOCKED_CODES[1], *CLOCKED_CODES[2])
        observed = (*CLOCKED_CODES[0], *CLOCKED_CODES[3], 0, 0, 0, 0)
        expected = tuple(SYMBOLS[mark] for mark in desired)
        stamps = tuple(1000 + i * 300 for i in range(len(expected)))
        trace = np.full((330, 2), .01)
        for stamp, mark in zip(stamps, observed, strict=True):
            if mark:
                sample = round((stamp + pocket_rhythm.TARGET_TAP_OFFSET_MS) / STEP_MS) + DELAY
                trace[sample - 1:sample + 2, mark - 1] = .98
        report = pocket_rhythm.score_clocked(expected, stamps, trace, 0)
        self.assertEqual((report["correct"], report["wrong"], report["rejected"]), (1, 1, 1))

    def test_foreign_movement_during_a_required_pause_vetoes_phrase(self):
        desired = CLOCKED_CODES[0]
        stamps = tuple(1000 + i * 300 for i in range(len(desired)))
        trace = np.full((190, 3), .01)
        for stamp, mark in zip(stamps, desired, strict=True):
            sample = round((stamp + pocket_rhythm.TARGET_TAP_OFFSET_MS) / STEP_MS) + DELAY
            channel = mark - 1 if mark else 2
            trace[sample - 1:sample + 2, channel] = .98
        expected = tuple(SYMBOLS[mark] for mark in desired)
        report = pocket_rhythm.score_clocked(expected, stamps, trace, 0)
        self.assertEqual((report["correct"], report["wrong"], report["rejected"], report["foreign_blocks"]), (0, 0, 1, 1))
        clean = pocket_rhythm.score_clocked(expected, stamps, trace[:, :2], 0)
        self.assertEqual(clean["correct"], 1)

    def test_foreign_event_head_can_reject_without_emitting_a_contact(self):
        gate = EventFilter(.66, .22)
        for _ in range(CONTEXT):
            self.assertIsNone(gate.push([.95, .02, .02, .01]))
        for _ in range(5):
            self.assertIsNone(gate.push([.02, .02, .03, .93]))
        hit = gate.push([.02, .02, .93, .03])
        self.assertEqual(hit["label"], "middle")

    def test_phrase_practice_keeps_the_same_phrase_for_three_blocks(self):
        for language in ("de", "en"):
            catalog = phrase_entries(language)
            self.assertEqual(len(catalog), 6)
            for entry in catalog:
                with self.subTest(entry=entry):
                    beats, phrase = pocket_rhythm.plan(entry["pattern"])
                    self.assertIn(phrase, pocket_code.SPRINT[language])
                    self.assertEqual((beats, phrase), (entry["cues"] * 3, entry["text"]))
                    self.assertEqual(beats.count("rest"), 3)
                    ring, same_phrase = pocket_rhythm.plan("ring-" + entry["pattern"])
                    self.assertEqual((ring, same_phrase),
                                     (tuple("ring" if cue == "middle" else cue for cue in beats), phrase))
        with self.assertRaisesRegex(ValueError, "Rhythmusmuster"):
            pocket_rhythm.plan("phrase-de-6")

    def test_phrase_rhythm_scores_three_complete_blocks_from_one_capture(self):
        with TemporaryDirectory() as path:
            device = FixtureBand()
            lab = pocket.PocketLab(Path(path), device)
            entry = phrase_entries("de")[0]
            pattern = "ring-" + entry["pattern"]
            with patch.object(signal, "unix_ms", return_value=ORIGIN + 1600):
                with self.assertRaisesRegex(ValueError, "Ringfinger"):
                    lab.rhythm_start("tasche-sitzend", pattern, 400)
                (Path(path) / "pocket-direct-index-ring.npz").touch()
                (Path(path) / "pocket-direct-index-ring-foreign.npz").touch()
                plan = lab.rhythm_start("tasche-sitzend", pattern, 400)
            raw = samples(2048 * 12)
            tap = np.arange(245)
            pulse = 1100 * np.hanning(len(tap)) * np.sin(tap * 1.31)
            for i, label in enumerate(plan["cues"]):
                if label != "rest":
                    index = round((plan["start_ms"] - ORIGIN + 60 + plan["interval"] * i) * 2.048)
                    channel = 0 if label == "index" else 4
                    raw[index:index+len(pulse), channel:channel + 3] = (32768 + pulse[:, None]).astype(np.uint16)
            device.data = frames(raw)
            end = plan["start_ms"] + plan["duration_ms"] + 1100
            with patch.object(signal, "unix_ms", return_value=end), patch.object(pocket, "EventWeights", FixtureEvents):
                result = lab.rhythm_finish(plan["id"])
                self.assertEqual(lab.rhythm_finish(plan["id"]), result)
            self.assertEqual(result["phrase"], entry["text"])
            self.assertEqual(result["fingers"], ["index", "ring"])
            ring = result["scores"]["direct_ring"]
            self.assertEqual(ring["clocked"]["correct"], 3)
            self.assertIn("ring", [event["label"] for event in ring["events"]])
            self.assertEqual(result["scores"]["direct_ring_foreign"]["clocked"]["correct"], 3)
            self.assertEqual(result["scores"]["direct_ring_joint"]["clocked"]["correct"], 3)

    def test_clocked_text_trial_picks_exactly_one_hundred_words_within_ring_buffer(self):
        for language in ("de", "en"):
            for ident in (str(i) for i in range(10)):
                cues, phrase, blocks = pocket_rhythm.scheduled(f"ring-phrase-{language}-100", ident)
                self.assertIsNone(phrase)
                self.assertEqual(sum(len(pocket_code.words(entry["text"])) for entry in blocks), 100)
                self.assertEqual(len(cues), len(blocks) * 4)
                self.assertLessEqual(len(blocks), pocket_rhythm.TEXT_MAX_BLOCKS)
                self.assertTrue(all(left != right for left, right in zip(blocks, blocks[1:])))
                self.assertFalse("middle" in cues)
        with self.assertRaisesRegex(ValueError, "3,3"):
            with TemporaryDirectory() as path:
                pocket.PocketLab(Path(path), FixtureBand()).rhythm_start("frei", "phrase-de-100", 400)

    def test_short_clocked_trial_uses_fifty_words_at_400_ms(self):
        for language in ("de", "en"):
            for ident in map(str, range(16)):
                cues, _, blocks = pocket_rhythm.scheduled(f"phrase-{language}-50", ident)
                self.assertEqual(sum(len(pocket_code.words(entry["text"])) for entry in blocks), 50)
                self.assertEqual(len(cues), len(blocks) * 4)
                self.assertLessEqual(len(blocks), pocket_rhythm.SHORT_TEXT_MAX_BLOCKS)
                self.assertTrue(all(left != right for left, right in zip(blocks, blocks[1:])))
        with TemporaryDirectory() as path:
            lab = pocket.PocketLab(Path(path), FixtureBand())
            with self.assertRaisesRegex(ValueError, "2,5"):
                lab.rhythm_start("tasche-sitzend", "phrase-de-50", 300)
            plan = lab.rhythm_start("tasche-sitzend", "phrase-de-50", 400)
            self.assertEqual(plan["expected_words"], 50)
            self.assertEqual(plan["phrase_beats"], 4)
            self.assertLessEqual(plan["duration_ms"] + pocket_rhythm.LEAD_MS + pocket_rhythm.TAIL_MS, 21_000)

    def test_clocked_text_trial_saves_verified_scores_from_a_single_span(self):
        for pattern, word_count, interval in (("ring-phrase-de-100", 100, 300), ("ring-phrase-de-50", 50, 400),
                                               ("guided-ring-phrase-de-50", 50, 400)):
            with self.subTest(pattern=pattern):
                self.assert_clocked_text_trial(pattern, word_count, interval)

    def assert_clocked_text_trial(self, pattern, word_count, interval):
        with TemporaryDirectory() as path:
            device = FixtureBand()
            lab = pocket.PocketLab(Path(path), device)
            (Path(path) / "pocket-direct-index-ring.npz").write_bytes(b"fixture")
            with patch.object(signal, "unix_ms", return_value=ORIGIN + 1600):
                plan = lab.rhythm_start("tasche-sitzend", pattern, interval)
            guided = pattern in pocket_rhythm.GUIDED_CLOCKED_TEXT
            self.assertEqual(plan["guided"], guided)
            raw = samples(2048 * 35)
            tap = np.arange(245)
            pulse = 1100 * np.hanning(len(tap)) * np.sin(tap * 1.31)
            for i, label in enumerate(plan["cues"]):
                if label != "rest":
                    index = round((plan["start_ms"] - ORIGIN + 60 + plan["interval"] * i) * 2.048)
                    channel = 0 if label == "index" else 4
                    raw[index:index+len(pulse), channel:channel + 3] = (32768 + pulse[:, None]).astype(np.uint16)
            device.data = frames(raw)[-4096:]
            now = plan["start_ms"] + plan["duration_ms"] + 900
            with patch.object(signal, "unix_ms", return_value=now), patch.object(pocket, "EventWeights", FixtureEvents):
                result = lab.rhythm_finish(plan["id"])
                self.assertEqual(lab.rhythm_finish(plan["id"]), result)
            text = result["scores"]["direct_ring"]["text"]
            self.assertTrue(text["exact"])
            self.assertEqual(text["correct_words"], word_count)
            self.assertEqual(text["expected_words"], word_count)
            self.assertEqual(text["word_error_rate"], 0)
            self.assertEqual(text["correct_text_words_per_minute"], 60 * word_count / text["seconds"])
            self.assertEqual(len(result["model_hashes"]["direct_ring"]), 64)
            self.assertEqual(result["guided"], guided)
            self.assertEqual(lab.health()["clocked_guided_text_trials"], int(guided))

    def test_two_donnings_keep_test_and_training_separate(self):
        with TemporaryDirectory() as path:
            lab = pocket.PocketLab(Path(path), FixtureBand())
            train = lab.new_round("tasche-sitzend", "train", "Sitz A")
            self.assertEqual(len(train["cues"]), 40)
            self.assertEqual(train["cues"].count("rest"), 8)
            with self.assertRaisesRegex(ValueError, "anderen Datenrolle"):
                lab.new_round("tasche-gehend", "test", " Sitz A ")
            test = lab.new_round("tasche-gehend", "test", "Sitz B")
            self.assertNotEqual(train["id"], test["id"])
            self.assertFalse(lab.health()["model"])
            self.assertEqual(lab.health()["reports"], [])

    def test_short_round_balances_two_contacts_and_rest(self):
        with TemporaryDirectory() as path:
            lab = pocket.PocketLab(Path(path), FixtureBand())
            short = lab.new_round("tasche-sitzend", "train", "Sitz Sprint", short=True)
            self.assertEqual(len(short["cues"]), 12)
            self.assertEqual({label: short["cues"].count(label) for label in set(short["cues"])},
                             {"rest": 4, "index": 4, "middle": 4})
            with self.assertRaisesRegex(ValueError, "außerhalb der Runde"):
                lab.collect(short["id"], 12, ORIGIN)

    def test_checked_phrase_rejects_all_one_edit_aliases(self):
        vocabulary = checked_book("de")
        self.assertEqual(audit(vocabulary)["valid_aliases"], 0)
        name = "ich bin unterwegs"
        block = vocabulary[name]
        for altered in (block, block[:-1], block + "0", str(1 - int(block[0])) + block[1:]):
            events = [{"label": pocket_code.LABELS[int(bit)], "stamp": 330 * i} for i, bit in enumerate(altered)]
            expected = name if altered == block else ""
            self.assertEqual(decode_events(events, "de", True, checked=True, end_stamp=330 * len(altered) + PAUSE_MS),
                             expected)

    def test_text_sprint_scores_committed_text_and_errors(self):
        expected = "ich bin gleich da / wir sehen uns später"
        report = pocket_code.text_score(expected, "ich bin gleich da wir treffen uns später", 10.)
        self.assertEqual(report["text_words"], 8)
        self.assertAlmostEqual(report["word_error_rate"], 1 / 8)
        self.assertGreater(report["standard_wpm"], report["corrected_standard_wpm"])
        self.assertFalse(report["exact"])
        self.assertTrue(pocket_code.text_score(expected, "Ich bin gleich da. Wir sehen uns später!", 10.)["exact"])
        with TemporaryDirectory() as path:
            lab = pocket.PocketLab(Path(path), FixtureBand())
            test = lab.text_trial("de", "sprint", "keys", "frei")
            scored = lab.score_text(test["id"], test["text"], .1)
            self.assertTrue(scored["exact"])
            self.assertEqual(lab.score_text(test["id"], "", .1), scored)

    def test_long_text_trial_uses_exactly_one_hundred_words(self):
        for language in ("de", "en"):
            for mode in ("sprint", "open", "sprint-open"):
                with self.subTest(language=language, mode=mode):
                    target = pocket.trial_prompt(language, mode, long=True)
                    self.assertEqual(len(pocket_code.words(target)), 100)
                    if mode == "sprint":
                        chunks = target.split(" / ")
                        self.assertEqual(len(set(chunks)), len(chunks))
                        self.assertTrue(all(chunk in pocket_code.SPRINT[language] for chunk in chunks))
        with TemporaryDirectory() as path:
            lab = pocket.PocketLab(Path(path), FixtureBand())
            with patch.object(signal, "unix_ms", return_value=ORIGIN + 2500):
                trial = lab.text_trial("de", "sprint", "keys", "frei", long=True)
            with patch.object(signal, "unix_ms", return_value=ORIGIN + 62500):
                report = lab.score_text(trial["id"], trial["text"], 60.0)
            self.assertEqual(trial["words"], 100)
            self.assertEqual(report["text_words_per_minute"], 100.0)
            self.assertEqual(report["word_error_rate"], 0.0)

    def test_sprint_replay_uses_only_recorded_fingers_and_handles_loss(self):
        codes = pocket_code.sprint_book("de")
        letters = pocket_code.sprint_letters()

        def symbols(sequence):
            return [{"label": pocket_code.LABELS[int(mark)]} for mark in sequence]

        phrase = "ich bin unterwegs"
        word = "Überraschung"
        events = symbols(codes[phrase][:2]) + [{"label": "gap"}]
        events += symbols(codes[phrase] + pocket_code.literal_code(word, codes, letters))
        self.assertEqual(decode_events(events, "de", True), phrase + " " + word)
        with TemporaryDirectory() as path:
            lab = pocket.PocketLab(Path(path), FixtureBand())
            with self.assertRaisesRegex(ValueError, "laufende Bandaufnahme"):
                lab.text_trial("de", "sprint", "band", "frei")
            lab.live = {"id": "test-live", "sprint": True, "detector": "peak"}
            with patch.object(signal, "unix_ms", return_value=ORIGIN + 2500):
                trial = lab.text_trial("de", "sprint", "band", "frei", "test-live")
            lab.live["challenge"].update(events=events, frames=500)
            with patch.object(signal, "unix_ms", return_value=ORIGIN + 9000):
                report = lab.score_text(trial["id"], trial["text"], .2)
            self.assertEqual(report["transcript"], phrase + " " + word)
            self.assertEqual(report["seconds"], 6.5)
            self.assertEqual(report["band_gaps"], 1)
            self.assertEqual(report["band_frames"], 500)
            self.assertFalse(report["exact"])
            with lab.connect() as db:
                details = db.execute("SELECT detector, received_frames FROM band_text_evidence").fetchone()
                self.assertEqual(details, ("peak", 500))

    def test_rhythm_scores_duplicates_and_rejected_events_separately(self):
        expected = ("index", "middle", "middle", "index")
        observed = [{"label": label, "time_ms": ms} for ms, label in (
            (100, "index"), (130, "index"), (510, "index"), (930, "uncertain"), (1700, "middle"))]
        score = pocket_rhythm.metrics(expected, (0, 400, 800, 1200), observed, 400)
        self.assertEqual((score["correct"], score["wrong"], score["missed"], score["extra"], score["rejected"]),
                         (1, 1, 2, 2, 1))
        self.assertEqual(score["precision"], .25)
        self.assertEqual(score["recall"], .25)

    def test_clocked_rhythm_scores_pause_activations_without_penalizing_clean_pauses(self):
        expected = ("rest", "index", "rest", "middle")
        observed = [{"label": label, "time_ms": ms} for ms, label in (
            (510, "index"), (910, "middle"), (925, "index"), (1310, "uncertain"))]
        score = pocket_rhythm.metrics(expected, (0, 400, 800, 1200), observed, 400)
        self.assertEqual((score["correct"], score["wrong"], score["missed"], score["extra"], score["rejected"]),
                         (1, 0, 1, 2, 1))
        self.assertEqual((score["rest_clean"], score["rest_false"]), (1, 1))
        self.assertEqual(score["recall"], .5)
        self.assertAlmostEqual(score["precision"], 1 / 3)

    def test_direct_events_wait_for_context_and_emit_one_contact_per_activation(self):
        gate = EventFilter(.66, .22)
        rest, index, middle = ([.94, .03, .03], [.02, .94, .04], [.02, .04, .94])
        for _ in range(CONTEXT):
            self.assertIsNone(gate.push(rest))
        hit = gate.push(index)
        self.assertEqual((hit["label"], hit["position"]), ("index", CONTEXT - DELAY))
        for _ in range(10):
            self.assertIsNone(gate.push(index))
        self.assertIsNone(gate.push(rest))
        self.assertIsNone(gate.push(rest))
        self.assertEqual(gate.push(middle)["label"], "middle")
        gate.clear()
        self.assertIsNone(gate.push(index))

    def test_longer_same_finger_gap_keeps_a_fast_finger_change(self):
        rest, index, middle = ([.94, .03, .03], [.02, .94, .04], [.02, .04, .94])

        def detect(second):
            gate = EventFilter(.66, .22, minimum_gap=8, same_finger_gap=14)
            probabilities = [rest] * CONTEXT + [index] + [rest] * 9 + [second]
            return [hit["label"] for row in probabilities if (hit := gate.push(row))]

        self.assertEqual(detect(index), ["index"])
        self.assertEqual(detect(middle), ["index", "middle"])

    def test_mixed_rounds_cover_all_ordered_pairs_with_separate_test_order(self):
        practice, _ = pocket_rhythm.plan("transitions")
        check, _ = pocket_rhythm.plan("transitions-check")
        self.assertNotEqual(practice, check)
        for pattern in (practice, check):
            neighbors = list(zip(pattern, pattern[1:]))
            self.assertEqual(len(set(neighbors)), 9)
            self.assertTrue(all(neighbors.count(pair) == 2 for pair in set(neighbors)))

    def test_held_mixed_round_does_not_unlock_model_training(self):
        with TemporaryDirectory() as path:
            lab = pocket.PocketLab(Path(path), FixtureBand())
            with lab.connect() as db:
                db.execute("INSERT INTO rhythm_trials (id,posture,pattern,interval,start_ms,raw,report) "
                           "VALUES (?,?,?,?,?,?,?)", ("held", "tasche-sitzend", "transitions-check", 500, 100, b"saved", "{}"))
            self.assertEqual(lab.health()["mixed_rounds"], {})
            with self.assertRaisesRegex(ValueError, "Speichere zuerst"):
                lab.fit_transitions("tasche-sitzend")
            with lab.connect() as db:
                db.execute("INSERT INTO rhythm_trials (id,posture,pattern,interval,start_ms,raw,report) "
                           "VALUES (?,?,?,?,?,?,?)", ("train", "tasche-sitzend", "transitions", 500, 200, b"saved", "{}"))
            self.assertEqual(lab.health()["mixed_rounds"], {"tasche-sitzend": 1})
            with patch.object(lab, "start_training") as start:
                self.assertEqual(lab.fit_transitions("tasche-sitzend"), {"started": True})
                self.assertIn("tasche-sitzend", start.call_args.args[1])

    def test_sprint_can_use_the_same_short_meta_gap_as_the_rhythm_test(self):
        with TemporaryDirectory() as path:
            device = FixtureBand()
            device.data = frames(samples(3 * signal.BAND_HZ))
            lab = pocket.PocketLab(Path(path), device)
            (Path(path) / "pocket-direct-meta-sprint.npz").write_bytes(b"fixture")
            (Path(path) / "pocket-direct-meta-personal-sprint.npz").write_bytes(b"personal fixture")
            with (patch.object(signal, "unix_ms", return_value=ORIGIN + 2500),
                  patch.object(pocket, "EventWeights", FixtureEvents)):
                fast = lab.arm(sprint=True, detector="direct_meta_125ms")
                self.assertEqual(fast["detector"], "direct_meta_125ms")
                self.assertEqual(lab.live["gate"].filter.minimum_gap, 8)
                self.assertEqual(lab.live["filter_gap_blocks"], 8)
                self.assertEqual(lab.live["model_name"], "pocket-direct-meta-sprint.npz")
                normal = lab.arm(sprint=True, detector="direct_meta")
                self.assertEqual(normal["detector"], "direct_meta")
                self.assertEqual(lab.live["filter_gap_blocks"], 14)
                switch = lab.arm(sprint=True, detector="direct_meta_personal_switch")
                self.assertEqual(switch["detector"], "direct_meta_personal_switch")
                self.assertEqual(lab.live["filter_gap_blocks"], 8)
                self.assertEqual(lab.live["filter_same_finger_blocks"], 18)
                self.assertEqual(lab.live["gate"].filter.same_finger_gap, 18)

    def test_rhythm_runs_both_detectors_on_one_saved_span(self):
        with TemporaryDirectory() as path:
            device = FixtureBand()
            lab = pocket.PocketLab(Path(path), device)
            for name in ("pocket-tcn-sprint.npz", "pocket-peak-sprint.npz", "pocket-meta-peak-sprint.npz"):
                (Path(path) / name).touch()
            with patch.object(signal, "unix_ms", return_value=ORIGIN + 1600):
                plan = lab.rhythm_start("tasche-sitzend", "pairs", 400)
            raw = samples(2048 * 10)
            tap = np.arange(245)
            pulse = 1100 * np.hanning(len(tap)) * np.sin(tap * 1.31)
            for i, label in enumerate(plan["cues"]):
                index = round((plan["start_ms"] - ORIGIN + 80 + plan["interval"] * i) * 2.048)
                channel = 0 if label == "index" else 4
                raw[index:index+len(tap), channel:channel + 3] = (32768 + pulse[:, None]).astype(np.uint16)
            device.data = frames(raw)
            with patch.object(signal, "unix_ms", return_value=ORIGIN + 8500), \
                    patch.object(pocket, "PocketModel", FixtureModel):
                result = lab.rhythm_finish(plan["id"])
                self.assertEqual(lab.rhythm_finish(plan["id"]), result)
            self.assertEqual(set(result["scores"]), {"release", "peak", "meta_peak"})
            release = result["scores"]["release"]
            peak = result["scores"]["peak"]
            self.assertEqual(release["correct"], 8)
            self.assertEqual(peak["correct"], 8)
            self.assertEqual(result["scores"]["meta_peak"], peak)
            with lab.connect() as db:
                self.assertGreater(db.execute("SELECT length(raw) FROM rhythm_trials").fetchone()[0], 100_000)

    def test_quiet_rhythm_uses_twenty_seconds_of_real_buffer_shape(self):
        with TemporaryDirectory() as path:
            band = FixtureBand()
            lab = pocket.PocketLab(Path(path), band)
            (Path(path) / "pocket-tcn-sprint.npz").touch()
            (Path(path) / "pocket-direct-sprint.npz").write_bytes(b"fixture")
            with patch.object(signal, "unix_ms", return_value=ORIGIN + 1600):
                plan = lab.rhythm_start("tasche-gehend", "quiet", 400)
            band.data = frames(samples(27 * signal.BAND_HZ, seed=17))
            with patch.object(signal, "unix_ms", return_value=plan["start_ms"] + plan["duration_ms"] + 1100), \
                    patch.object(pocket, "PocketModel", FixtureModel), patch.object(pocket, "EventWeights", FixtureEvents):
                result = lab.rhythm_finish(plan["id"])
            self.assertEqual((plan["cues"], plan["duration_ms"]), ((), 20_000))
            self.assertEqual(result["quiet_seconds"], 20.0)
            self.assertIsNone(result["contacts_per_second"])
            self.assertEqual(result["scores"]["release"]["extra"], 0)
            self.assertEqual(lab.health()["rhythm_trials"], 1)
            self.assertEqual(lab.health()["quiet_rhythm_trials"], 1)
            self.assertEqual(len(result["model_hashes"]["direct"]), 64)
            tested = result["scores"]["direct"]["phrase_false_activations"]
            self.assertEqual({name: row["maximum_phrases"] for name, row in tested.items()},
                             dict.fromkeys(("four_slow", "four_fast", "seven_corrected", "seven_exact"), 0))
            self.assertEqual([row["blocks"] for row in tested["four_slow"]["phases"]], [12] * 4)

    def test_quiet_phrase_measurement_counts_only_text_codes_within_the_measured_interval(self):
        first = 1050
        trace = np.full((1450, 2), .005)
        for block, code in enumerate((CLOCKED_CODES[0], CLOCKED_CODES[-1])):
            for beat, symbol in enumerate(code):
                if symbol:
                    stamp = first + (4 * block + beat) * 400
                    center = round((stamp + pocket_rhythm.TARGET_TAP_OFFSET_MS) / STEP_MS) + DELAY
                    trace[center - 1:center + 2, symbol - 1] = .99
        score = pocket_rhythm.phrase_false_activations(trace, 0, first, pocket_rhythm.QUIET_MS)
        self.assertEqual(score["four_slow"]["phases"][0]["outputs"], [{"block": 1, "phrase_id": 0}])

        one_finger = np.full_like(trace, .005)
        for beat, symbol in enumerate(pocket_one_finger.CODES[0]):
            if symbol and beat != 1:
                stamp = first + beat * 300
                center = round((stamp + pocket_rhythm.TARGET_TAP_OFFSET_MS) / STEP_MS) + DELAY
                one_finger[center - 1:center + 2, 0] = .99
        score = pocket_rhythm.phrase_false_activations(one_finger, 0, first, pocket_rhythm.QUIET_MS)
        self.assertEqual(score["seven_corrected"]["phases"][0]["outputs"], [{"block": 1, "phrase_id": 0}])
        self.assertEqual(score["seven_exact"]["maximum_phrases"], 0)

    def test_clocked_rhythm_saves_the_full_span_including_pauses(self):
        with TemporaryDirectory() as path:
            band = FixtureBand()
            lab = pocket.PocketLab(Path(path), band)
            (Path(path) / "pocket-tcn-sprint.npz").touch()
            with patch.object(signal, "unix_ms", return_value=ORIGIN + 1600):
                plan = lab.rhythm_start("tasche-sitzend", "clocked", 600)
            self.assertEqual((len(plan["cues"]), plan["cues"].count("rest"), plan["duration_ms"]), (16, 4, 9000))
            band.data = frames(samples(15 * signal.BAND_HZ, seed=17))
            end = plan["start_ms"] + plan["duration_ms"] + 1100
            with patch.object(signal, "unix_ms", return_value=end), patch.object(pocket, "PocketModel", FixtureModel):
                result = lab.rhythm_finish(plan["id"])
            self.assertAlmostEqual(result["beats_per_second"], 5 / 3)
            self.assertIsNone(result["contacts_per_second"])
            self.assertEqual(result["scores"]["release"]["rest_clean"], 4)
            self.assertEqual(result["scores"]["release"]["missed"], 12)


if __name__ == "__main__":
    unittest.main()
