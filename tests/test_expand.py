# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import json
import random
import tempfile
import tomllib
import unittest
from pathlib import Path

from veya_model.cards import APP_ACTIONS
from veya_model.expand import MORE_SENTENCES, NOT_GENERATED, ROOT, Expander, SlotValues, conversions, expander, main
from veya_model.lexicon import parse
from veya_model.matcher import SHARED_PHRASES, Matcher

PER_PHRASE = 5
PHONE_CHECKS = ROOT / "data/checks/phone.toml"
SLOT_CHECKS = ROOT / "data/checks/slots.toml"


class ExpandTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = expander(seed=7)
        cls.sentences = list(cls.gen.intents(PER_PHRASE))

    def test_the_same_seed_gives_the_same_sentences(self):
        again = [s.to_json() for s in expander(seed=7).intents(PER_PHRASE)]
        self.assertEqual([s.to_json() for s in self.sentences], again)
        other = [s.to_json() for s in expander(seed=8).intents(PER_PHRASE)]
        self.assertNotEqual(again, other)

    def test_labels_round_trip_through_the_matcher(self):
        for sentence in self.sentences:
            found = self.gen.matcher.resolve(sentence.text)
            self.assertEqual(sentence.intent, found.intent, sentence.text)
            self.assertEqual({n: v for n, _, _, v in sentence.slots}, dict(found.match.slots), sentence.text)

    def test_spans_point_at_the_slot_values(self):
        with_slots = [s for s in self.sentences if s.slots]
        self.assertGreater(len(with_slots), 100)
        for sentence in with_slots:
            for record in sentence.to_json()["slots"]:
                self.assertEqual(record["value"], sentence.text[record["start"] : record["end"]], sentence.text)

    def test_every_intent_yields_sentences(self):
        matcher = self.gen.matcher
        self.assertEqual(set(matcher.intents), {s.intent for s in self.sentences})
        # Installed apps' actions and shortcuts exist only on a phone that has those apps: no default lists
        installed = {i for i in matcher.lexicon.intents if i == "app.shortcut" or i.startswith(APP_ACTIONS)}
        self.assertEqual(installed, set(matcher.skipped))
        self.assertEqual({"command.app", "follow.up"}, set(NOT_GENERATED))
        self.assertEqual(
            set(matcher.lexicon.intents) - set(NOT_GENERATED) - installed, set(matcher.intents) - set(SHARED_PHRASES)
        )

    def test_typed_addresses_only_for_the_address_handler(self):
        for sentence in self.sentences:
            to = {n: v for n, _, _, v in sentence.slots}.get("to")
            if sentence.intent.startswith("compose.email"):
                self.assertEqual(sentence.intent == "compose.email.address", "@" in (to or ""), sentence.text)

    def test_records_have_the_documented_shape(self):
        record = next(s for s in self.sentences if s.slots).to_json()
        self.assertEqual({"text", "intent", "slots"}, set(record))
        self.assertEqual({"name", "start", "end", "value"}, set(record["slots"][0]))

    def test_drops_are_counted_not_kept(self):
        report = self.gen.report
        self.assertEqual(len(self.sentences), sum(report.kept.values()))
        self.assertGreater(sum(report.dropped.values()), 0)

    def test_an_empty_list_cannot_produce_text(self):
        m = Matcher(parse("[intent x]\n0.9 show {type=<types>}"), lists={"types": []}, fillers=False)
        gen = Expander(m)
        self.assertEqual([], list(gen.intent("x", 3)))
        self.assertEqual({("x", "impossible"): 9}, dict(gen.report.dropped))

    def test_slot_values_are_pluggable(self):
        class Names(SlotValues):
            def bundle(self, intent, rng: random.Random):
                return {"who": ["ada", "grace"]}

        m = Matcher(parse("[intent call]\n0.9 call {who}( now)?"), fillers=False)
        texts = {s.text for s in Expander(m, Names(), seed=1).intent("call", 10)}
        self.assertLessEqual(texts, {"call ada", "call grace", "call ada now", "call grace now"})
        self.assertEqual(4, len(texts))

    def test_constrained_slots_walk_their_own_regex(self):
        m = Matcher(parse("[intent dial]\n0.9 dial {number=\\d{3} \\d{4}}"), fillers=False)
        for sentence in Expander(m, seed=2).intent("dial", 5):
            self.assertRegex(sentence.text, r"^dial \d{3} \d{4}$")

    def test_conversions_get_more_sentences_than_one_phrase_allows(self):
        phrases = len(self.gen.matcher.phrases["math.convert"])
        made = sum(1 for s in self.sentences if s.intent == "math.convert")
        self.assertGreater(made, PER_PHRASE * phrases)
        self.assertLessEqual(made, PER_PHRASE * phrases * MORE_SENTENCES["math.convert"])

    def test_every_unit_converts_from_and_to_others_of_its_kind(self):
        values = self.gen.matcher.lexicon.values
        pairs = conversions()
        sources = {p["source"].split(" ", 1)[1] for p in pairs}
        targets = {p["target"] for p in pairs}
        for kind in ("unit.length", "unit.mass", "unit.volume", "unit.temperature.zero"):
            self.assertLessEqual(set(values[kind]), sources & targets, kind)
            for p in pairs:
                source = p["source"].split(" ", 1)[1]
                if source in values[kind]:
                    self.assertIn(p["target"], values[kind], p)
                    self.assertNotEqual(values[kind][source], values[kind][p["target"]], p)

    def test_never_kilometres_to_miles(self):
        length = self.gen.matcher.lexicon.values["unit.length"]
        for p in conversions():
            source = p["source"].split(" ", 1)[1]
            self.assertFalse(length.get(source) == 1000 and length.get(p["target"]) == 1609.344, p)
        self.assertIn("convert 5 km to miles", PHONE_CHECKS.read_text(encoding="utf-8"))

    def test_no_map_value_shares_a_word_with_a_checked_place(self):
        checks = tomllib.loads(SLOT_CHECKS.read_text(encoding="utf-8"))["check"]
        places = [c["slots"]["subject"] for c in checks if c["action"] == "command.map"]
        self.assertTrue(places)
        held = {word for place in places for word in place.split()} - {"the", "city"}
        for value in SlotValues().bundle("command.map", random.Random(0))["subject"]:
            self.assertFalse(held & set(value.split()), value)


class CommandLineTest(unittest.TestCase):
    def test_writes_jsonl_and_prints_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "nested" / "sample.jsonl"
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                self.assertEqual(0, main(["--per-phrase", "2", "--seed", "1", "--out", str(out)]))
            records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(records)
        report = printed.getvalue()
        self.assertIn("command.timer", report)
        self.assertRegex(report, r"command\.app +skipped")
        self.assertIn(f"total: {len(records)} kept", report)


if __name__ == "__main__":
    unittest.main()
