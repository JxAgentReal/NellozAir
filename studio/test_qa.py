import errno
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from nelloz import DIGITS, KEYS, Lexicon, Session, visible
from test_nelloz import exact_keys, query_keys


SCRIPT = Path(__file__).with_name("nelloz.py")
DE = "Im fünften Stock prüft Jörg sämtliche Maße: ‚Passt das Regal neben die Tür?‘ — 2,05 m × 90 cm. "
EN = "At 07:45, Eve asked, “Could you double-check the invoice before we leave?” It’s €42.50. "
UNICODE = "e\u0301 | é | 𐍈 | 🙂 | 👩\u200d🔬 | Straße | \x1b[p | \x00 | \U0010ffff\t\n"


class QATests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "shortcuts.json"
        self.session = Session(Lexicon(self.path))

    def keys(self, keys):
        return [self.session.feed(json.loads(json.dumps({"v": 1, "action": KEYS[key],
                                                        "source": "simulated-band"}))) for key in keys]

    def launch(self, *args, **kwargs):
        return subprocess.Popen(
            [sys.executable, "-X", "utf8", str(SCRIPT), "--learned", str(self.path), *args],
            **kwargs,
        )

    def test_long_exact_text_through_cli(self):
        original = (DE + EN) * 12 + UNICODE
        with self.launch("--line", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE) as proc:
            out, err = proc.communicate((exact_keys(original) + "p/\n").encode(), timeout=30)
            self.assertEqual(proc.returncode, 0, err)
        self.assertEqual(out.decode().splitlines()[-1], "Endtext: " + visible(original))
        self.assertFalse(self.path.exists())

    def test_unicode_scalar_boundaries_and_recovery(self):
        for invalid in (0xd800, 0xdfff, 0x110000, 0x3fffff):
            code = "".join(DIGITS[(invalid >> shift) & 3] for shift in range(20, -1, -2))
            self.session.reset()
            self.keys("uuu" + code)
            self.assertEqual(self.session.status, "Ungültiger Unicode-Codepunkt.")
            self.assertEqual(self.session.draft, "")
            self.assertIsNone(self.keys("p")[-1])
        self.session.reset()
        value = "\x00\x1f\x7f\ud7ff\ue000\U0010ffff" + UNICODE
        self.assertEqual(self.keys(exact_keys(value) + "p")[-1], value)

    def test_shortcut_lengths_unknown_and_explicit_learning(self):
        for query in ("q", "äq", "q" * 257):
            self.session.reset()
            self.keys("o" + query_keys(query))
            self.assertEqual(self.session.query, query)
            self.assertEqual(self.session.candidates, [])
            self.assertIsNone(self.keys("p")[-1])
            self.keys("," + exact_keys("Ein neuer Text.") + "po" + query_keys(query) + "h,")
        reloaded = Lexicon(self.path)
        self.assertEqual({key: len(values) for key, values in reloaded.learned.items()},
                         {"q": 1, "äq": 1, "q" * 257: 1})
        self.assertEqual(reloaded.suggest("q" * 257), ["Ein neuer Text."])

    def test_collision_edit_correction_abort(self):
        self.keys("o" + query_keys("kdmesb"))
        self.assertEqual(len(self.session.candidates), 2)
        self.assertEqual(self.session.output, "")
        self.keys("nnn;m" + exact_keys("!") + ",")
        self.assertEqual(self.session.output, "")
        self.assertEqual(self.session.draft, "")
        self.assertEqual(self.session.query, "")
        self.keys("o" + query_keys("kdmesb") + "n;m" + exact_keys("!"))
        expected = "Kannst du mir einen Schreibtisch bringen!"
        self.assertEqual(self.keys("p")[-1], expected)
        self.keys("m")
        self.assertEqual(self.session.output, expected[:-1])

    def test_invalid_events_preserve_pending_and_state(self):
        self.keys("jj")
        for event in ({}, None, [], {"v": "1"}, {"v": 1.0}, {"v": True},
                      {"v": 2, "action": "confirm"}, {"v": 1},
                      {"v": 1, "action": {}}, {"v": 1, "action": "digit4"},
                      {"v": 1, "action": "quit"}):
            with self.subTest(event=event), self.assertRaises(ValueError):
                self.session.feed(event)
            self.assertEqual(self.session.pending, "jj")
            self.assertEqual(self.session.output, "")
        self.assertEqual(self.keys("jp")[-1], "a")

    def test_failed_save_preserves_previous_file_and_memory(self):
        self.keys(exact_keys("Original") + "po" + query_keys("qx") + "h,")
        original = self.path.read_bytes()
        self.keys(exact_keys("Replacement") + "po" + query_keys("qx"))
        with patch("nelloz.os.replace", side_effect=OSError("simulierter Dateifehler")):
            self.keys("h")
        self.assertIn("konnte nicht gespeichert werden", self.session.status)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(self.session.lexicon.learned, {"qx": ["Original"]})
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_corrupt_shortcut_file_reports_cli_error_without_overwrite(self):
        invalid = b'{"qx":42}'
        self.path.write_bytes(invalid)
        with self.launch("--line", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE) as proc:
            _, err = proc.communicate(b"/", timeout=5)
            self.assertEqual(proc.returncode, 2)
        self.assertIn("Kürzeldatei", err.decode())
        self.assertEqual(self.path.read_bytes(), invalid)

    @unittest.skipUnless(os.name == "posix", "POSIX PTY erforderlich")
    def test_real_interactive_terminal(self):
        import pty
        import termios

        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        original = termios.tcgetattr(slave)
        proc = self.launch(stdin=slave, stdout=slave, stderr=slave)
        def stop():
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
        self.addCleanup(stop)
        output = bytearray()

        def read_until(marker):
            end = time.monotonic() + 5
            while marker not in output:
                self.assertTrue(select.select([master], [], [], max(0, end - time.monotonic()))[0],
                                output[-600:].decode(errors="replace"))
                try:
                    output.extend(os.read(master, 65536))
                except OSError as error:
                    if error.errno != errno.EIO:
                        raise
                    self.fail("Terminal vor Erreichen des erwarteten Zustands beendet.")

        read_until(b"/ Ende")
        os.write(master, exact_keys("Ä, OK!").encode())
        read_until("Entwurf: Ä, OK!".encode())
        output.clear()
        os.write(master, b"\x1bp\x1b[97;3u\x1b[200~p,-\x1b[201~o")
        read_until("Kürzel: ".encode())
        self.assertIsNone(proc.poll(), "Einfügen darf die Sitzung nicht beenden.")
        self.assertIn("Vorhersage".encode(), output)
        self.assertIn("Text: \r\nEntwurf: Ä, OK!".encode(), output)
        self.assertNotIn("Bestätigt.".encode(), output)
        output.clear()
        os.write(master, b"op")
        read_until("Bestätigt.".encode())
        os.write(master, b"o" + query_keys("wge").encode() + b"n")
        read_until(b"> 2/2 Wir gehen essen.")
        os.write(master, b"p-")
        read_until("Endtext: Ä, OK!Wir gehen essen.".encode())
        self.assertEqual(proc.wait(timeout=5), 0)
        self.assertEqual(termios.tcgetattr(slave), original)


if __name__ == "__main__":
    unittest.main()
