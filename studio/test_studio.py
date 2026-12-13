import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import studio_model as m


ROOT = Path(__file__).resolve().parent


class StudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = [m.demo_session(i, "train" if i < 3 else "validation") for i in range(4)]
        cls.model, cls.validation = m.train(cls.records)
        assert cls.model == json.loads(json.dumps(cls.model))

    def test_holdout_and_safe_model_roundtrip(self):
        score = m.test(self.model, m.demo_session(4, "test"))
        self.assertEqual((score["total"], score["accepted"]), (24, 22))
        self.assertEqual(sum(row["uncertain"] for row in score["matrix"].values()), 2)
        self.assertEqual(score["rest_false_activation"], 0)
        broken = dict(self.model, scale=[0] * len(self.model["scale"]))
        with self.assertRaisesRegex(ValueError, "Modellskala"):
            m.load_model(broken)

    def test_reject_role_id_exact_copies_and_overlap(self):
        s = m.demo_session(4, "test")
        with self.assertRaisesRegex(ValueError, "keine Testsitzung"):
            m.train([*self.records, s])
        for update, pattern in [
            ({"session_id": "demo-0"}, "bereits"),
            ({"trials": copy.deepcopy(self.records[0]["trials"])}, "bekannte Messfenster"),
        ]:
            invalid = {**s, **update}
            with self.assertRaisesRegex(ValueError, pattern):
                m.test(self.model, invalid)
        s["trials"][0]["start_ms"] = self.records[0]["trials"][0]["start_ms"] + 100
        with self.assertRaisesRegex(ValueError, "überlappen"):
            m.test(self.model, s)
        duplicate = copy.deepcopy(self.records)
        duplicate[-1]["trials"][0]["start_ms"] = self.records[0]["trials"][0]["start_ms"] + 100
        with self.assertRaisesRegex(ValueError, "überlappen"):
            m.train(duplicate)

    def test_practice_is_stateless_and_rejects_outliers(self):
        config = self.model["profile"]
        window = {"v": 1, "profile": config, "samples": [[1e6] * 3] * 20}
        snapshot = json.dumps(self.model)
        self.assertEqual(m.practice(self.model, window)["label"], "uncertain")
        self.assertEqual(json.dumps(self.model), snapshot)
        with self.assertRaisesRegex(ValueError, "anderes Messprofil"):
            m.practice(self.model, {**window, "profile": {**config, "channels": ["B", "A", "C"]}})

    def test_csv_cli_to_session_and_practice(self):
        data = m.demo_session(9, "train")["trials"][:]
        with tempfile.TemporaryDirectory(prefix="Nelloz Import Ü ") as folder:
            root = Path(folder)
            plan = root / "Zeitmarken.json"
            csv = root / "Messdaten.csv"
            plan.write_text(json.dumps({"format": "nelloz-plan-v1", "session_id": "qa-csv",
                "role": "train", "trials": [{"window_start_ms": t["start_ms"], "label": t["label"],
                 "trial_id": t["trial_id"]} for t in data]}), encoding="utf-8")
            csv.write_text("unix_ms,A,B,C\n" + "".join(
                str(t["start_ms"] + i * 25) + "," + ",".join(map(str, row)) + "\n"
                for t in data for i, row in enumerate(t["samples"])), encoding="utf-8")
            base = [sys.executable, "-B", "-X", "utf8", str(ROOT / "studio_import.py"), "--csv", str(csv),
                    "--source", "qa-simulated-export", "--hz", "40"]
            result = subprocess.check_output([*base, "--plan", str(plan)], encoding="utf-8")
            self.assertEqual(m.session(json.loads(result))["counts"], {"rest": 8, "index": 8, "middle": 8})
            result = subprocess.check_output([*base, "--window-ms", str(data[0]["start_ms"])], encoding="utf-8")
            self.assertEqual(len(json.loads(result)["samples"]), 20)
            broken = subprocess.run([*base, "--window-ms", "1"], encoding="utf-8", capture_output=True)
            self.assertEqual(broken.returncode, 2)
            self.assertIn("fehlen CSV-Daten", broken.stderr)
            plan.write_text(plan.read_text(encoding="utf-8"), encoding="utf-16")
            csv.write_text(csv.read_text(encoding="utf-8"), encoding="utf-16")
            saved = root / "Ergebnis Ü.json"
            direct = subprocess.run([*base, "--plan", str(plan), "--output", str(saved)],
                                    encoding="utf-8", capture_output=True, check=True)
            self.assertEqual(direct.stdout, "")
            original = saved.read_bytes()
            self.assertEqual(m.session(json.loads(original))["counts"], {"rest": 8, "index": 8, "middle": 8})
            replaced = subprocess.run([*base, "--plan", str(plan), "--output", str(saved)],
                                      encoding="utf-8", capture_output=True)
            self.assertEqual(replaced.returncode, 2)
            self.assertIn("Zieldatei existiert bereits", replaced.stderr)
            self.assertEqual(saved.read_bytes(), original)
            absent = root / "Fehler.json"
            broken = subprocess.run([*base, "--window-ms", "1", "--output", str(absent)],
                                    encoding="utf-8", capture_output=True)
            self.assertEqual(broken.returncode, 2)
            self.assertFalse(absent.exists())

    def test_local_server_entrypoint_and_origin(self):
        with subprocess.Popen([sys.executable, "-B", str(ROOT / "studio.py"), "--no-browser"],
                              stdout=subprocess.PIPE, encoding="utf-8") as process:
            try:
                prefix = process.stdout.readline().strip()
                self.assertTrue(prefix.startswith("http://127.0.0.1:"))
                with urlopen(prefix, timeout=5) as response:
                    self.assertIn("Trainingsstudio", response.read().decode())
                    self.assertIn("connect-src 'self'", response.headers["Content-Security-Policy"])
                def post(path, raw, origin):
                    req = Request(prefix + path, json.dumps(raw).encode(),
                                  {"Content-Type": "application/json", "Origin": origin})
                    with urlopen(req, timeout=5) as response:
                        return json.loads(response.read())
                fitted = post("/api/demo", {}, prefix)
                checked = post("/api/test", {"model": fitted["model"], "demo": True}, prefix)
                self.assertEqual(checked["report"]["accepted"], 22)
                with self.assertRaises(HTTPError) as error:
                    post("/api/demo", {}, "http://example.invalid")
                self.assertEqual(error.exception.code, 403)
            finally:
                process.terminate()


if __name__ == "__main__":
    unittest.main()
