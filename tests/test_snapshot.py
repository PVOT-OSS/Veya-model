# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import hashlib
import tomllib
import unittest
from pathlib import Path

from veya_model.lexicon import load

ROOT = Path(__file__).resolve().parent.parent


class SnapshotTest(unittest.TestCase):
    """The committed lexicon is exactly what veya.toml pins, so the repo works without Veya."""

    def setUp(self):
        self.pin = tomllib.loads((ROOT / "veya.toml").read_text(encoding="utf-8"))
        self.files = sorted((ROOT / "data/lexicon").glob("*.lex"))

    def test_snapshot_matches_the_pinned_checksums(self):
        expected = self.pin["files"]
        self.assertEqual(sorted(expected), [f.name for f in self.files])
        for file in self.files:
            self.assertEqual(expected[file.name], hashlib.sha256(file.read_bytes()).hexdigest(), file.name)

    def test_english_is_always_there_and_parses(self):
        lexicon = load(ROOT / "data/lexicon/en.lex")
        for intent in ["command.timer", "math.calculate", "talk.greeting", "calendar.next"]:
            self.assertIn(intent, lexicon.intents)
        self.assertIn("subject", lexicon.slots)
