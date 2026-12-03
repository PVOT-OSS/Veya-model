# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import unittest

from veya_model.ambiguity import Ambiguous, ambiguous, split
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


if __name__ == "__main__":
    unittest.main()
