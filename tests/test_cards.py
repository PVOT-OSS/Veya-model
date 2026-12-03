# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import html
import re
import subprocess
import tomllib
import unittest
from pathlib import Path

from veya_model.cards import MAX_PIECES, NONE, SAYS, SLOT_KINDS, Card, cards, format_card, pieces
from veya_model.expand import expander

ROOT = Path(__file__).resolve().parent.parent


class CardsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = expander().matcher
        cls.cards = cards(cls.matcher)
        cls.by_id = {c.action: c for c in cls.cards}

    def test_one_card_per_action_plus_none(self):
        self.assertEqual([*self.matcher.intents, NONE], [c.action for c in self.cards])
        self.assertEqual(set(self.matcher.intents), set(SAYS))
        self.assertLessEqual(set(SLOT_KINDS), set(SAYS))

    def test_the_contract_format(self):
        self.assertEqual(
            "action: command.timer\nsays: Set a timer\nslots: subject (a duration)\n"
            "examples: set timer | set timer 10 minutes | set 10 minutes timer | timer 10 minutes | "
            "10 minutes timer | countdown 10 minutes",
            self.by_id["command.timer"].text,
        )
        self.assertEqual("action: none\nsays: Nothing Veya can do\nslots:\nexamples:", self.by_id[NONE].text)

    def test_cards_are_deterministic(self):
        again = [c.text for c in cards(expander(seed=99).matcher)]
        self.assertEqual([c.text for c in self.cards], again)

    def test_examples_resolve_to_their_action(self):
        for card in self.cards[:-1]:
            self.assertTrue(card.examples, card.action)
            for example in card.examples:
                self.assertEqual(card.action, self.matcher.resolve(example).intent, example)

    def test_cards_fit_the_budget(self):
        for card in self.cards:
            self.assertLessEqual(pieces(card.text), MAX_PIECES, card.action)
            self.assertLessEqual(len(card.examples), 6)

    def test_email_cards_tell_contacts_from_addresses(self):
        self.assertIn("to (a contact name)", self.by_id["compose.email"].text)
        self.assertIn("to (an email address)", self.by_id["compose.email.address"].text)
        self.assertTrue(all("@" in e for e in self.by_id["compose.email.address"].examples))

    def test_a_kind_can_be_swapped_for_a_negative(self):
        timer = self.by_id["command.timer"]
        self.assertIn("slots: subject (a time)", timer.with_kind("subject", "a time").text)
        self.assertEqual(timer.examples, timer.with_kind("subject", "a time").examples)

    def test_fields_that_would_break_the_format_are_refused(self):
        with self.assertRaises(ValueError):
            format_card("x", "says", (), ("a | b",))
        with self.assertRaises(ValueError):
            format_card("x", "two\nlines", (), ())
        self.assertEqual(Card("x", "X", (("a", "b"),), ("c",)).to_json()["slots"], [{"name": "a", "kind": "b"}])


def _veya_strings(commit: str) -> dict[str, str] | None:
    """English strings per `module name` at [commit] of ../Veya, or None without that checkout."""
    checkout = ROOT / tomllib.loads((ROOT / "veya.toml").read_text(encoding="utf-8"))["veya"]["local_checkout"]
    out: dict[str, str] = {}
    for module in ("platform/android", "capabilities", "platform/binder"):
        shown = subprocess.run(
            ["git", "-C", str(checkout), "show", f"{commit}:{module}/src/main/res/values/strings.xml"],
            capture_output=True,
            text=True,
        )
        if shown.returncode != 0:
            return None
        for name, value in re.findall(r'<string name="([^"]+)">([^<]*)</string>', shown.stdout):
            out[f"{module} {name}"] = html.unescape(value).replace("\\'", "'")
    return out


class DisplayNamesTest(unittest.TestCase):
    def test_says_is_veyas_display_name_at_the_pinned_commit(self):
        commit = tomllib.loads((ROOT / "veya.toml").read_text(encoding="utf-8"))["veya"]["commit"]
        strings = _veya_strings(commit)
        if strings is None:
            self.skipTest("no Veya checkout with the pinned commit")
        for action, (says, resource) in SAYS.items():
            self.assertEqual(strings.get(resource), says, action)


if __name__ == "__main__":
    unittest.main()
