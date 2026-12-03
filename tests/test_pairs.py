# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import random
import unittest

from veya_model.pairs import (
    BroadCards,
    BroadPair,
    bio,
    bio_tags,
    broad_pairs,
    label,
    says,
    spans,
    tainted_labels,
    vary,
)


def row(text, action, origin, source="massive", slots=None):
    return {"text": text, "action": action, "origin": origin, "source": source, "slots": slots}


class LabelTest(unittest.TestCase):
    def test_label(self):
        self.assertEqual(label("massive:alarm_set"), "alarm_set")
        self.assertEqual(label("snips:PlayMusic"), "playmusic")
        self.assertIsNone(label("clinc150:oos"))
        self.assertIsNone(label("app.open#0"))

    def test_says(self):
        self.assertEqual(says("alarm_set"), "Alarm set")
        self.assertEqual(says("PlayMusic"), "Play music")
        self.assertEqual(says("book_flight"), "Book flight")


class BroadPairsTest(unittest.TestCase):
    def test_tainted_labels_come_from_any_split(self):
        splits = {
            "train": [row("what time is it", "time.now", "massive:datetime_query")],
            "test_unseen": [row("days until may", "date.until", "massive:datetime_query"),
                            row("bye", "talk.goodbye", "clinc150:goodbye", "clinc150")],
        }
        self.assertEqual(tainted_labels(splits, {"date.until", "talk.goodbye"}), {"datetime_query", "goodbye"})

    def test_pairs_use_own_labels_and_oos_is_none(self):
        rows = [
            row("wake me at 7", "command.alarm", "massive:alarm_set"),
            row("what is love", "none", "clinc150:oos", "clinc150"),
            row("days until may", "date.until", "massive:datetime_query"),
            row("set a timer", "command.timer", "command.timer#0", "veya-lexicon"),
        ]
        pairs = broad_pairs(rows, excluded={"datetime_query"})
        self.assertEqual(pairs, [BroadPair("wake me at 7", "alarm_set"), BroadPair("what is love", "none")])

    def test_cards(self):
        pairs = [BroadPair(t, "alarm_set") for t in ("a", "b", "c|d", "e")] + [BroadPair("x", "none")]
        cards = BroadCards(pairs)
        self.assertEqual(cards.actions, ["alarm_set", "none"])
        self.assertEqual(
            cards.card("alarm_set", k=2), "action: alarm_set\nsays: Alarm set\nslots:\nexamples: a | b")
        self.assertEqual(cards.card("none"), "action: none\nsays: Nothing Veya can do\nslots:\nexamples:")
        drawn = cards.card("alarm_set", random.Random(3), avoid={"a"})
        examples = drawn.split("examples: ")[1].split(" | ")
        self.assertNotIn("a", examples)
        self.assertTrue(set(examples) <= {"b", "c d", "e"})


class VaryTest(unittest.TestCase):
    def test_keeps_a_subset_of_examples(self):
        card = "action: x\nsays: X\nslots:\nexamples: a | b | c"
        for seed in range(20):
            out = vary(card, random.Random(seed))
            head, examples = out.split("examples: ")
            self.assertEqual(head, "action: x\nsays: X\nslots:\n")
            items = examples.split(" | ")
            self.assertTrue(1 <= len(items) <= 3)
            self.assertTrue(set(items) <= {"a", "b", "c"})
        self.assertEqual(vary("action: none\nsays: N\nslots:\nexamples:", random.Random(1)),
                         "action: none\nsays: N\nslots:\nexamples:")


class BioTest(unittest.TestCase):
    def test_tags_and_back(self):
        tags = bio_tags(["subject", "to"])
        self.assertEqual(tags, ["O", "B-subject", "I-subject", "B-to", "I-to"])
        text = "set a timer for 10 minutes"
        offsets = [(0, 0), (0, 3), (4, 5), (6, 11), (12, 15), (16, 18), (19, 26), (0, 0), (0, 0)]
        slots = [{"name": "subject", "start": 16, "end": 26, "value": "10 minutes"}]
        ids = bio(offsets, slots, tags)
        self.assertEqual(ids, [-100, 0, 0, 0, 0, 1, 2, -100, -100])
        self.assertEqual(spans([tags[i] if i >= 0 else "O" for i in ids], offsets, text), {"subject": "10 minutes"})

    def test_no_slots_is_all_outside(self):
        self.assertEqual(bio([(0, 0), (0, 3), (0, 0)], [], ["O"]), [-100, 0, -100])

    def test_stray_inside_starts_a_span(self):
        self.assertEqual(spans(["O", "I-to", "I-to"], [(0, 3), (4, 7), (8, 11)], "say hey sam"), {"to": "hey sam"})


if __name__ == "__main__":
    unittest.main()
