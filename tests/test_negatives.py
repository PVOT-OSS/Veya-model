# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import random
import unittest
from collections import Counter

from veya_model.cards import NONE, cards
from veya_model.dataset import DEFAULT_HELD_OUT, Row, veya_rows
from veya_model.expand import SlotValues, expander
from veya_model.negatives import (
    CONFUSABLE,
    EXCLUDED,
    NEAR_MISS,
    SLOT_KIND,
    UNSURE,
    confusable,
    confusion,
    excluded,
    near_miss,
    negatives,
    value_pool,
)


class NegativesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen = expander(seed=1)
        cls.matcher = gen.matcher
        cls.rows = list(veya_rows(gen, 5))
        cls.table = confusion(cls.matcher, cls.rows, gen.report)
        cls.cards = {c.action: c for c in cards(cls.matcher)}
        cls.pool = value_pool(SlotValues())
        cls.allowed = set(cls.cards) - set(DEFAULT_HELD_OUT)
        cls.rows = [r for r in cls.rows if r.action in cls.allowed]  # as for train: held-out rows are elsewhere
        cls.negs = negatives(cls.matcher, cls.rows, cls.cards, cls.table, cls.pool, cls.allowed, seed=1)

    def row(self, text, action):
        found = self.matcher.resolve(text)
        spans = tuple((n, *found.match.spans[n], v) for n, v in found.match.slots.items())
        return Row(text, action, "veya-lexicon", text, "test", spans)

    def test_the_matcher_reports_the_known_look_alikes(self):
        for pair in [
            ("summary.context", "summary.text"),
            ("command.text", "command.text.contact"),
            ("command.call", "command.call.contact"),
        ]:
            self.assertGreater(self.table[pair], 0, pair)

    def test_lone_catch_alls_are_not_look_alikes(self):
        self.assertEqual(0, self.table[("command.timer", "math.calculate")])
        self.assertNotIn("math.calculate", confusable(self.matcher, self.row("set timer 10 minutes", "command.timer"), {}, self.allowed))

    def test_a_number_is_a_look_alike_of_a_name(self):
        wrong = confusable(self.matcher, self.row("call 555 0100", "command.call"), self.table, self.allowed)
        self.assertEqual("command.call.contact", wrong[0])

    def test_negatives_never_name_held_out_actions(self):
        for negative in self.negs:
            self.assertIn(negative.negative, self.allowed, negative)
            self.assertIn(negative.action, self.allowed, negative)

    def test_every_kind_is_made(self):
        made = Counter(n.kind for n in self.negs)
        self.assertEqual({CONFUSABLE, SLOT_KIND, NEAR_MISS, EXCLUDED}, set(made))

    def test_slot_kind_negatives_alter_only_a_kind(self):
        for negative in (n for n in self.negs if n.kind == SLOT_KIND):
            right = self.cards[negative.action].text
            self.assertEqual(negative.action, negative.negative)
            self.assertNotEqual(right, negative.card)
            self.assertEqual(right.split("\nslots:")[0], negative.card.split("\nslots:")[0])
            self.assertEqual(right.split("\nexamples:")[1], negative.card.split("\nexamples:")[1])

    def test_near_misses_are_labelled_with_what_veya_answers(self):
        misses = [n for n in self.negs if n.kind == NEAR_MISS]
        self.assertGreater(len(misses), 20)
        for miss in misses:
            found = self.matcher.resolve(miss.text)
            self.assertEqual(miss.action, found.intent or NONE, miss.text)
            self.assertNotEqual(miss.action, miss.negative)
            self.assertNotIn(miss.action, UNSURE)
            for name, start, end, value in miss.slots:
                self.assertEqual(value, miss.text[start:end])

    def test_a_typed_address_misses_the_contact_emailer(self):
        row = self.row("email sam@example.com", "compose.email.address")
        miss = near_miss(self.matcher, row, ["sam lee"], self.allowed, random.Random(0))
        self.assertEqual(("email sam lee", "compose.email"), (miss.text, miss.action))

    def test_battery_and_find_my_phone_are_always_look_alikes(self):
        battery = [n for n in self.negs if n.kind == CONFUSABLE and n.action == "device.battery"]
        found = [n for n in self.negs if n.kind == CONFUSABLE and n.action == "device.find"]
        self.assertTrue(battery and found)
        self.assertEqual({"device.find"}, {n.negative for n in battery if n.negative == "device.find"})
        self.assertEqual({n.text for n in battery}, {n.text for n in battery if n.negative == "device.find"})
        self.assertEqual({n.text for n in found}, {n.text for n in found if n.negative == "device.battery"})

    def test_a_refused_word_before_the_name_is_no_email(self):
        row = self.row("email sam", "compose.email")
        row = Row(row.text, row.action, row.source, row.template, "compose.email#1", row.slots)
        found = [excluded(self.matcher, row, self.allowed | {NONE}, random.Random(k)) for k in range(5)]
        self.assertEqual({("email from sam", NONE, "compose.email")}, {(n.text, n.action, n.negative) for n in found})
        self.assertFalse([n for n in self.negs if n.kind == EXCLUDED and n.action == NONE])  # none isn't allowed

    def test_refused_words_that_keep_the_answer_make_nothing(self):
        row = self.row("call mom", "command.call.contact")
        row = Row(row.text, row.action, row.source, row.template, "command.call.contact#0", row.slots)
        for k in range(5):
            n = excluded(self.matcher, row, self.allowed | {NONE}, random.Random(k))
            self.assertTrue(n is None or n.action != "command.call.contact")

    def test_excluded_templates_are_not_taught(self):
        misses = [n for n in self.negs if n.kind == NEAR_MISS]
        blocked = {(m.action, m.template) for m in misses}
        again = negatives(self.matcher, self.rows, self.cards, self.table, self.pool, self.allowed, 1, blocked)
        self.assertEqual([], [n for n in again if n.kind == NEAR_MISS])

    def test_excluded_texts_are_not_taught(self):
        texts = {n.text for n in self.negs if n.kind == NEAR_MISS}
        again = negatives(self.matcher, self.rows, self.cards, self.table, self.pool, self.allowed, 1, (), texts)
        self.assertEqual([], [n for n in again if n.kind == NEAR_MISS])

    def test_the_same_seed_gives_the_same_negatives(self):
        again = negatives(self.matcher, self.rows, self.cards, self.table, self.pool, self.allowed, seed=1)
        self.assertEqual([n.to_json() for n in self.negs], [n.to_json() for n in again])


if __name__ == "__main__":
    unittest.main()
