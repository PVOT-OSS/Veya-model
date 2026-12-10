# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import random
import unittest

from veya_model.pairs import (
    BroadCards,
    BroadPool,
    CardPool,
    WriterLabels,
    routing,
    BroadPair,
    bio,
    bio_tags,
    broad_pairs,
    label,
    says,
    spans,
    tainted_labels,
    teacher_view,
    validation_unseen,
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
        self.assertEqual(cards.actions, ["alarm_set"])
        self.assertEqual(
            cards.card("alarm_set", k=2), "action: alarm_set\nsays: Alarm set\nslots: none\nexamples: a | b")
        drawn = cards.card("alarm_set", random.Random(3), avoid={"a"})
        examples = drawn.split("examples: ")[1].split(" | ")
        self.assertNotIn("a", examples)
        self.assertTrue(set(examples) <= {"b", "c d", "e"})


class PoolTest(unittest.TestCase):
    CARD = {
        "action": "command.timer", "says": "Set a timer", "slots": [{"name": "subject", "kind": "duration"}],
        "examples": ["set a timer for {subject}", "{subject} timer", "count down from {subject}"],
        "text": "action: command.timer\nsays: Set a timer\nslots: subject (duration)\n"
                "examples: set a timer for {subject} | {subject} timer | count down from {subject}",
    }

    def test_card_pool_keeps_the_real_card_and_varies_the_rest(self):
        templates = {"command.timer": ["timer for {subject}", "start a {subject} timer", "set timer", "bad {other}"]}
        pool = CardPool([self.CARD], templates, seed=1)
        self.assertEqual(self.CARD["text"], pool.real["command.timer"])
        self.assertEqual(pool.texts(), CardPool([self.CARD], templates, seed=1).texts())
        for text in pool.variants["command.timer"]:
            self.assertTrue(text.startswith("action: command.timer\nsays: Set a timer\nslots: subject (duration)"))
            self.assertNotIn("{other}", text)
        for text in pool.synthetic["command.timer"]:
            self.assertFalse(text.startswith("action: command.timer"))
            self.assertIn("(duration)", text)
        self.assertEqual(self.CARD["text"], pool.pick("command.timer", random.Random(1), real=1.0, synthetic=0.0))

    def test_validation_unseen_labels_have_cards_from_train_and_requests_from_validation_and_test(self):
        splits = {
            "train": [row("is it time to flip a coin", "none", "clinc150:flip_coin"), row("hi", "none", "massive:greet")],
            "validation": [row("flip a coin for me", "none", "clinc150:flip_coin")],
            "test": [row("heads or tails", "none", "clinc150:flip_coin"), row("bye", "none", "clinc150:goodbye")],
        }
        cards, rows = validation_unseen(splits, ["flip_coin"])
        self.assertEqual(["flip_coin"], list(cards))
        self.assertIn("examples: is it time to flip a coin", cards["flip_coin"])
        self.assertEqual([("flip a coin for me", "flip_coin"), ("heads or tails", "flip_coin")],
                         [(r["text"], r["action"]) for r in rows])

    def test_the_teacher_reads_a_card_as_requests_with_plain_values(self):
        from veya_model.cards import card

        text = card("compose.reply", "Suggest replies", [("to", "person"), ("body", "text")],
                    ["reply to {to}", "reply to {to} saying {body}"]).text
        self.assertEqual(["suggest replies", "reply to sam", "reply to sam saying something"], teacher_view(text))
        bare = card("talk.goodbye", "Say goodbye", [], ["bye", "see you"]).text
        self.assertEqual(["say goodbye", "bye", "see you"], teacher_view(bare))

    def test_broad_pool_avoids_the_requests_own_text(self):
        pool = BroadPool(BroadCards([BroadPair(t, "alarm_set") for t in "abcdefgh"]), seed=1)
        for _ in range(20):
            self.assertNotIn(" a |", pool.pick("alarm_set", random.Random(_), {"a"}) + " |")

    def test_routing_rows_are_normalised_and_labelled_with_cards(self):
        rows = {r["text"]: r for r in routing(str.lower)}
        self.assertEqual("compose.email", rows["email sam@example.com"]["action"])
        self.assertEqual("writer.answer", rows["tell me a joke"]["action"])
        self.assertEqual("none", rows["what is the meaning of life"]["action"])
        self.assertEqual(("search.phone", "full"), (rows["search for dinner"]["action"], rows["search for dinner"]["engine"]))
        self.assertEqual("none", rows["answer 42"]["action"])  # math's own check is not mirrored

    def test_writer_labels(self):
        label = WriterLabels()
        self.assertEqual(1.0, label({"action": "none", "origin": "clinc150:tell_joke", "source": "clinc150"}))
        self.assertEqual(0.0, label({"action": "none", "origin": "clinc150:balance", "source": "clinc150"}))
        self.assertEqual(0.0, label({"action": "command.timer", "origin": "command.timer#1", "source": "veya-lexicon"}))
        self.assertIsNone(label({"action": "none", "origin": "clinc150:oos", "source": "clinc150"}))
        self.assertEqual(1.0, label({"action": "writer.answer", "origin": "clinc150:tell_joke", "source": "clinc150"}))
        self.assertEqual(1.0, label({"action": "writer.answer", "origin": "writer.answer#0", "source": "veya-lexicon"}))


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

    def test_a_stray_piece_inside_a_word_opens_no_span(self):
        # "pls timer 10 min" as pieces pl ##s timer 10 min: the phone check phase 2.1 read as subject "s"
        text = "pls timer 10 min"
        offsets = [(0, 0), (0, 2), (2, 3), (4, 9), (10, 12), (13, 16), (0, 0)]
        tags = ["I-subject", "O", "I-subject", "O", "B-subject", "I-subject", "I-subject"]
        self.assertEqual(spans(tags, offsets, text), {"subject": "10 min"})

    def test_a_span_that_opens_with_b_wins_over_a_stray_one(self):
        text = "hey sam call tom"
        offsets = [(0, 3), (4, 7), (8, 12), (13, 16)]
        self.assertEqual(spans(["O", "I-to", "O", "B-to"], offsets, text), {"to": "tom"})

    def test_the_same_slot_on_the_next_word_extends_the_span(self):
        text = "timer 10 min"
        self.assertEqual(spans(["O", "B-subject", "B-subject"], [(0, 5), (6, 8), (9, 12)], text), {"subject": "10 min"})


if __name__ == "__main__":
    unittest.main()
