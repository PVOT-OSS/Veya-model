# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

from veya_model.search import Checks, fit, load, score


class SearchTest(unittest.TestCase):
    def test_every_query_names_listed_items(self):
        checks = load()
        self.assertGreaterEqual(len(checks.queries), 50)
        for _, wanted in checks.queries:
            self.assertLessEqual(wanted, checks.items.keys())

    def test_a_query_names_only_listed_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "search.toml"
            path.write_text('[items]\na = "x"\n\n[[query]]\ntext = "q"\nitems = ["b"]\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load(path)

    def test_a_query_is_found_at_its_best_wanted_item(self):
        checks = Checks({"a": "", "b": "", "c": ""}, (("first", frozenset({"a"})), ("either", frozenset({"b", "c"}))))
        result = score([[0.9, 0.1, 0.5], [0.9, 0.2, 0.3]], checks)
        self.assertEqual(result["top1"], 50.0)
        self.assertEqual(result["top3"], 100.0)
        self.assertEqual(result["mrr"], 0.75)
        self.assertEqual(result["misses"], [{"query": "either", "rank": 2, "first": "a"}])

    def test_the_threshold_keeps_the_most_wanted_pairs_at_the_precision(self):
        checks = Checks({"a": "", "b": ""}, (("q", frozenset({"a"})), ("r", frozenset({"b"}))))
        # pairs best first: q-a 0.9 yes, r-a 0.8 no, r-b 0.7 yes, q-b 0.1 no
        self.assertEqual(fit([[0.9, 0.1], [0.8, 0.7]], checks, precision=0.6), (0.7, 1.0))
        self.assertEqual(fit([[0.9, 0.1], [0.8, 0.7]], checks, precision=0.8), (0.9, 0.5))
        self.assertEqual(fit([[0.1, 0.9], [0.8, 0.2]], checks, precision=0.8), (None, 0.0))


if __name__ == "__main__":
    unittest.main()
