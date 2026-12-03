# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import unittest
from collections import defaultdict

from veya_model.dataset import (
    DEFAULT_HELD_OUT,
    TEST,
    TEST_UNSEEN,
    TRAIN,
    VALIDATION,
    VEYA,
    Row,
    clean,
    split_external,
    split_veya,
    template,
    veya_rows,
)
from veya_model.expand import expander


class PairsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = expander(seed=3)
        cls.rows = list(veya_rows(cls.gen, 4))

    def test_rows_carry_action_slots_and_template(self):
        timer = next(r for r in self.rows if r.action == "command.timer" and r.slots)
        self.assertEqual(VEYA, timer.source)
        self.assertIn("{subject}", timer.template)
        self.assertRegex(timer.origin, r"^command\.timer#\d+$")
        record = timer.to_json()
        self.assertEqual({"text", "action", "slots", "source", "origin", "template"}, set(record))

    def test_template_replaces_spans_from_the_end(self):
        slots = (("to", 6, 9, "sam"), ("body", 17, 20, "hey"))
        self.assertEqual("email {to} saying {body}", template("email sam saying hey", slots))

    def test_the_same_seed_splits_the_same_way(self):
        first = split_veya(self.rows, DEFAULT_HELD_OUT, seed=1)
        again = split_veya(list(veya_rows(expander(seed=3), 4)), DEFAULT_HELD_OUT, seed=1)
        self.assertEqual([(r.text, r.split) for r in first], [(r.text, r.split) for r in again])
        other = split_veya(self.rows, DEFAULT_HELD_OUT, seed=2)
        self.assertNotEqual([r.split for r in first], [r.split for r in other])


class SplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(veya_rows(expander(seed=3), 6))
        cls.split = split_veya(cls.rows, DEFAULT_HELD_OUT, seed=5)

    def test_templates_never_cross_splits(self):
        where = defaultdict(set)
        for row in self.split:
            where[(row.action, row.template)].add(row.split)
        self.assertTrue(all(len(s) == 1 for s in where.values()))

    def test_held_out_actions_are_only_in_test_unseen(self):
        for row in self.split:
            self.assertEqual(row.action in DEFAULT_HELD_OUT, row.split == TEST_UNSEEN, row)
        self.assertEqual(set(DEFAULT_HELD_OUT), {r.action for r in self.split if r.split == TEST_UNSEEN})

    def test_every_seen_action_trains_and_most_are_tested(self):
        by_action = defaultdict(set)
        for row in self.split:
            by_action[row.action].add(row.split)
        seen = {a: s for a, s in by_action.items() if a not in DEFAULT_HELD_OUT}
        self.assertTrue(all(TRAIN in s for s in seen.values()))
        self.assertGreater(sum(TEST in s for s in seen.values()), len(seen) * 0.8)
        self.assertGreater(sum(VALIDATION in s for s in seen.values()), len(seen) * 0.6)

    def test_card_templates_stay_in_train(self):
        tested = next(r for r in self.split if r.action == "command.timer" and r.split == TEST)
        pinned = {("command.timer", tested.template)}
        again = split_veya(self.rows, DEFAULT_HELD_OUT, seed=5, train_templates=pinned)
        moved = [r for r in again if r.action == "command.timer" and r.template == tested.template]
        self.assertTrue(moved)
        self.assertTrue(all(r.split == TRAIN for r in moved))

    def test_external_rows_keep_their_split_unless_held_out(self):
        rows = [Row("bye now", "talk.goodbye", "x", "bye now", "goodbye", split=TRAIN),
                Row("hi", "talk.greeting", "x", "hi", "greet", split=VALIDATION)]
        self.assertEqual([TEST_UNSEEN, VALIDATION], [r.split for r in split_external(rows, DEFAULT_HELD_OUT)])


class CleanTest(unittest.TestCase):
    def row(self, text, action, split, source="s"):
        return Row(text, action, source, text, "o", split=split)

    def test_conflicts_duplicates_and_card_examples_are_dropped(self):
        rows = [
            self.row("call mom", "command.call.contact", TEST),
            self.row("call mom", "command.call.contact", TRAIN),
            self.row("play chess", "command.play", TRAIN),
            self.row("play chess", "none", TEST, source="other"),
            self.row("set timer", "command.timer", TEST),
            self.row("set timer", "command.timer", TRAIN),
            self.row("hi", "talk.greeting", VALIDATION),
        ]
        kept, report = clean(rows, card_examples={"hi"})
        self.assertEqual([("call mom", TRAIN), ("set timer", TRAIN)], [(r.text, r.split) for r in kept])
        self.assertEqual(2, sum(report.conflicts.values()))
        self.assertEqual({("s", TEST): 2}, dict(report.duplicates))
        self.assertEqual({("s", VALIDATION): 1}, dict(report.card_examples))
        self.assertEqual(5, report.total())


if __name__ == "__main__":
    unittest.main()
