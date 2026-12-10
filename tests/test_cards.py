# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Cards are built exactly like Veya's ActionCards.kt: the golden files of ActionCardsTest, copied with the
lexicon snapshot into data/lexicon/action-cards/, must come out byte for byte."""

import unittest
from pathlib import Path

from veya_model.cards import (
    APP_ACTIONS,
    CARD_OF,
    KINDS,
    MAX_EXAMPLES,
    PLACEHOLDER,
    Card,
    built_in,
    card,
    card_action,
    cards,
    join,
    of_lexicon,
)
from veya_model.lexicon import parse
from veya_model.matcher import HELPERS, english

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "data/lexicon/action-cards"


def app_actions(text: str) -> list[Card]:
    """ActionCardsTest.appActions: `key: value` lines, a blank line between actions."""
    out = []
    for block in text.strip().split("\n\n"):
        action = says = ""
        slots, examples = [], []
        for line in block.split("\n"):
            key, _, value = line.partition(": ")
            if key == "id":
                action = value
            elif key == "name":
                says = value
            elif key == "slot":
                slots.append((value.split(" ", 1)[0], value.split(" ", 1)[1] if " " in value else ""))
            elif key == "example":
                examples.append(value)
        out.append(card(action, says, slots, examples))
    return out


class CardsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = english()
        cls.cards = cards(cls.matcher)
        cls.by_id = {c.action: c for c in cls.cards}

    def test_built_in_cards_match_veyas_golden_file(self):
        self.assertEqual((GOLDEN / "builtin-cards.txt").read_text(encoding="utf-8"), join(self.cards))

    def test_app_cards_match_veyas_golden_file(self):
        built = app_actions((GOLDEN / "app-actions.txt").read_text(encoding="utf-8"))
        self.assertEqual((GOLDEN / "app-cards.txt").read_text(encoding="utf-8"), join(built))

    def test_every_action_veya_resolves_has_a_card(self):  # ActionCardsTest.everyActionVeyaResolvesHasACard
        lexicon = self.matcher.lexicon
        # ActionCardsTest.PHRASES_ONLY: app.shortcut answers with the app's own shortcut, not a card
        phrases_only = set(CARD_OF) | set(HELPERS) | {"app.shortcut"}
        self.assertEqual(set(lexicon.intents) - phrases_only, set(lexicon.cards))
        self.assertEqual({a for a in lexicon.cards if not a.startswith(APP_ACTIONS)}, set(self.by_id))
        self.assertEqual("compose.email", card_action("compose.email.address"))
        self.assertEqual("command.timer", card_action("command.timer"))

    def test_app_action_cards_come_only_from_installed_apps_and_are_well_formed(self):
        declared = [a for a in self.matcher.lexicon.cards if a.startswith(APP_ACTIONS)]
        self.assertTrue(declared)
        for action in declared:
            self.assertNotIn(action, self.by_id)
            c = of_lexicon(self.matcher.lexicon, action)
            self.assertTrue(all(k in KINDS for _, k in c.slots), action)
            self.assertGreaterEqual(len(c.examples), 3, action)

    def test_slots_and_kinds_are_real_ones(self):
        for c in self.cards:
            self.assertTrue(all(k in KINDS for _, k in c.slots), c.action)
            named = {n for e in c.examples for n in PLACEHOLDER.findall(e)}
            self.assertLessEqual(named, {n for n, _ in c.slots}, c.action)
            self.assertGreaterEqual(len(c.examples), 3, c.action)

    def test_every_kind_of_whitespace_becomes_one_space(self):
        built = card(" a.b\t", "Do\n\tit \r\n now\u000b\u000c", [], ["  Go\tNow  ", "", "   "])
        self.assertEqual("action: a.b\nsays: Do it now\nslots: none\nexamples: go now", built.text)

    def test_examples_are_cleaned_and_capped(self):
        built = card("x", "X", [("a", "someday")], ["I’m {a}", "i'm {a}", "a | b", *(f"e{i}" for i in range(20))])
        self.assertEqual(("i'm {a}", *(f"e{i}" for i in range(MAX_EXAMPLES - 1))), built.examples)
        self.assertEqual((("a", "text"),), built.slots)

    def test_the_first_language_with_a_card_keeps_it(self):
        lexicon = parse("[card a]\nsays: Eins\nexample: eins").merge(
            parse("[card a]\nsays: One\nexample: one\n[card b]\nsays: Two\nexample: two")
        )
        self.assertEqual(["Eins", "Two"], [c.says for c in built_in(lexicon)])

    def test_slots_come_from_the_phrases_in_order(self):
        lexicon = parse(
            "[words thing]\nmilk | eggs\n[intent list.add]\n0.9 add {item=<thing>} to {list}\n"
            "0.9 put {count=\\d{1,3}} {item} on {list}\n[card list.add]\nsays: Add\nslot count: number\nexample: add {item}"
        )
        self.assertEqual("slots: item (text), list (text), count (number)", built_in(lexicon)[0].text.split("\n")[2])

    def test_a_kind_can_be_swapped_for_a_negative(self):
        timer = self.by_id["command.timer"]
        self.assertIn("slots: subject (time)", timer.with_kind("subject", "time").text)
        self.assertEqual(timer.examples, timer.with_kind("subject", "time").examples)


if __name__ == "__main__":
    unittest.main()
