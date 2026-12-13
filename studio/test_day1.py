import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from nelloz import KEYS
from test_nelloz import exact_keys, query_keys


ROOT = Path(__file__).resolve().parent
EXAMPLE = ROOT / "beispiel.jsonl"


class DayOneTests(unittest.TestCase):
    def adapter(self, *args, input_text=None):
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(ROOT / "adapter.py"), *map(str, args)],
            input=input_text, stdin=subprocess.DEVNULL if input_text is None else None,
            encoding="utf-8", capture_output=True, timeout=10,
        )

    def test_demo_is_repeatable(self):
        first = self.adapter("--demo")
        second = self.adapter("--demo")
        self.assertEqual((first.returncode, second.returncode), (0, 0))
        self.assertEqual(first.stdout, second.stdout)
        self.assertIn("Demo OK · 13 Ereignisse", first.stdout)

    def test_file_and_stdin_and_dry_run(self):
        file_replay = self.adapter("--input", EXAMPLE)
        stdin_replay = self.adapter("--input", "-", input_text="\ufeff" + EXAMPLE.read_text(encoding="utf-8"))
        self.assertEqual((file_replay.returncode, stdin_replay.returncode), (0, 0))
        self.assertEqual(file_replay.stdout, stdin_replay.stdout)
        dry = self.adapter("--input", EXAMPLE, "--dry-run")
        self.assertEqual(dry.returncode, 0)
        for replay, event_type in ((file_replay, "confirmed"), (dry, "would_confirm")):
            states = list(map(json.loads, replay.stdout.splitlines()))
            self.assertEqual([row["text"] for row in states if row["type"] == event_type],
                             ["Wir gehen essen."])
            self.assertEqual(states[-1]["events"], 13)
            self.assertEqual(states[-1]["state"]["output"], "Wir gehen essen.")

    def test_stream_flushes_before_eof(self):
        # Child waits for further input while the parent waits for its first output.
        # A timer kills the process if the event was not flushed.
        import threading
        with subprocess.Popen(
            [sys.executable, "-B", str(ROOT / "adapter.py"), "--input", "-"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        ) as proc:
            timer = threading.Timer(5, proc.kill)
            timer.start()
            try:
                proc.stdin.write(b'{"v":1,"action":"digit0"}\n')
                proc.stdin.flush()
                self.assertEqual(json.loads(proc.stdout.readline())["state"]["pending"], "j")
                proc.stdin.close()
                self.assertEqual(json.loads(proc.stdout.readline())["type"], "end")
                self.assertEqual(proc.wait(timeout=5), 0)
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()

    def test_bad_line_stops_consumption(self):
        for invalid in ("{", "[]", '{"v":2,"action":"confirm"}', '{"v":1,"action":"quit"}'):
            with self.subTest(invalid=invalid):
                out = self.adapter("--input", "-", input_text=(
                    '{"v":1,"action":"digit0"}\n\n' + invalid + '\n{"v":1,"action":"confirm"}\n'
                ))
                self.assertEqual(out.returncode, 2)
                self.assertIn("Zeile 3", out.stderr)
                states = list(map(json.loads, out.stdout.splitlines()))
                self.assertEqual(len(states), 1)
                self.assertEqual(states[0]["state"]["pending"], "j")

    def test_learning_requires_explicit_path_to_persist(self):
        keys = exact_keys("Leihregal") + "po" + query_keys("qx") + "h"
        events = "".join(json.dumps({"v": 1, "action": KEYS[key]}) + "\n" for key in keys)
        with TemporaryDirectory(prefix="Nelloz QA ") as directory:
            path = Path(directory) / "test kürzel.json"
            rejected = self.adapter("--input", "-", "--dry-run", "--learned", path, input_text=events)
            self.assertEqual(rejected.returncode, 2)
            self.assertFalse(path.exists())
            dry = self.adapter("--input", "-", "--dry-run", input_text=events)
            self.assertEqual(dry.returncode, 0)
            self.assertIn("diese Sitzung", dry.stdout)
            saved = self.adapter("--input", "-", "--learned", path, input_text=events)
            self.assertEqual(saved.returncode, 0)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"qx": ["Leihregal"]})

    def test_missing_file_reports_clear_error(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "nicht vorhanden.jsonl"
            out = self.adapter("--input", path)
        self.assertEqual(out.returncode, 2)
        self.assertEqual(out.stdout, "")
        self.assertIn("Replay fehlgeschlagen", out.stderr)


if __name__ == "__main__":
    unittest.main()
