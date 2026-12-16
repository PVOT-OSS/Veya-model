# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path

from veya_model.voice import text

GOLDEN = Path(text.__file__).parent / "golden" / "normalise.tsv"


class NormaliseTest(unittest.TestCase):
    def test_golden(self):
        for line in GOLDEN.read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            written, spoken = line.split("\t")
            with self.subTest(written=written):
                self.assertEqual(spoken, text.normalise(written))

    def test_numbers(self):
        self.assertEqual("one hundred and one", text.cardinal(101))
        self.assertEqual("two thousand and five", text.cardinal(2005))
        self.assertEqual("one million two hundred thousand", text.cardinal(1_200_000))
        self.assertEqual("twelfth", text.ordinal(12))
        self.assertEqual("twenty third", text.ordinal(23))
        self.assertEqual("twentieth", text.ordinal(20))
        self.assertEqual("two thousand and nine", text.year(2009))
        self.assertEqual("nineteen oh five", text.year(1905))

    def test_only_spoken_characters_remain(self):
        out = text.normalise("Hi 👋 <b>there</b> #1 — ok?")
        self.assertRegex(out, r"^[a-z0-9'.,?! ]+$")

    def test_leaves_words_alone(self):
        self.assertEqual("open the camera.", text.normalise("Open the camera."))


if __name__ == "__main__":
    unittest.main()
