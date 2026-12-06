# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import tomllib
import unittest
from pathlib import Path

from veya_model import phrases

ROOT = Path(__file__).resolve().parent.parent


class PhrasesTest(unittest.TestCase):
    def test_clean_normalises_bounds_and_excludes_evaluated_requests(self):
        out = phrases.clean(["Thank you, goodbye!", "reply to sam", "ça va", "", "123",
                             " ".join(["word"] * 13), "So long"], str.lower, exclude={"reply to sam"})
        self.assertEqual(out, ["so long", "thank you, goodbye!"])

    def test_every_phrase_source_is_a_pinned_training_source(self):
        sources = tomllib.loads((ROOT / "data/sources.toml").read_text(encoding="utf-8"))
        for name in ("taskmaster", "multiwoz", "open-english-wordnet"):
            self.assertEqual(sources[name]["use"], "train", name)
            self.assertTrue(sources[name]["files"], name)
            self.assertIn("{file}", sources[name]["download"], name)


if __name__ == "__main__":
    unittest.main()
