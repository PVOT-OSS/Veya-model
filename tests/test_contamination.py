# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import unittest

from veya_model.contamination import Index, measure


class ContaminationTest(unittest.TestCase):
    def test_overlap_and_coverage(self):
        index = Index(["set a timer for ten minutes", "call mom now"], largest=4)
        result = measure(index, ["set a timer for an hour", "call mom", "what is the weather", "call mom now"], (4,))
        self.assertEqual(4, result.rows)
        self.assertEqual(1, result.exact)
        self.assertEqual(3, result.overlap[4])  # "set a timer for", "call mom" inside a text, the exact one
        self.assertEqual(2, result.covered[4])
        self.assertEqual({"rows": 4, "exact": 1, "overlap": {"4": 3}, "covered": {"4": 2}}, result.to_json())

    def test_n_larger_than_the_index_is_refused(self):
        with self.assertRaises(ValueError):
            measure(Index([], largest=2), ["a b c"], (4,))


if __name__ == "__main__":
    unittest.main()
