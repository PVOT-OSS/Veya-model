# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import unittest

from veya_model.ambiguity import Ambiguous, ambiguous, build, split
from veya_model.matcher import english


class AmbiguityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = english()

    def test_veya_asks_between_a_settings_page_and_an_app(self):
        self.assertEqual(("app.open", "settings.open"), ambiguous(self.matcher, "open wifi"))

    def test_clear_requests_and_unmirrored_checks_are_not_ambiguous(self):
        self.assertIsNone(ambiguous(self.matcher, "set a timer for 10 minutes"))
        self.assertIsNone(ambiguous(self.matcher, "schedule tomorrow"))  # Veya's event handler decides

    def test_split_is_seeded_and_skips_texts_of_other_splits(self):
        rows = [Ambiguous(f"open page {i}", ("a", "b")) for i in range(10)]
        once = split(rows, 1, exclude={"open page 3": "test"})
        self.assertEqual(once, split(rows, 1, exclude={"open page 3": "test"}))
        self.assertEqual(9, len(once))
        self.assertEqual({"train": 4, "validation": 2, "test": 3}, {s: sum(r.split == s for r in once) for s in ("train", "validation", "test")})

    def test_build_adds_more_training_rows_and_keeps_evaluation_as_drawn(self):
        first = build(1, per_phrase=10, more=0)
        more = build(1, per_phrase=10, more=40)
        evaluation = [r for r in first if r.split != "train"]
        self.assertEqual(evaluation, [r for r in more if r.split != "train"])
        self.assertGreater(len(more), len(first))
        self.assertFalse({r.text for r in more if r.split == "train"} & {r.text for r in evaluation})


if __name__ == "__main__":
    unittest.main()
