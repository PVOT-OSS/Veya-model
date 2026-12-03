# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import unittest
from pathlib import Path

from veya_model.lexicon import LexiconError, load, parse

ROOT = Path(__file__).resolve().parent.parent

SAMPLE = """
# a comment
[words light]
flashlight | flash light
torch
[values number]
one = 1
a couple = 2
[intent device.torch.on]
0.95 (turn|switch) on (the )?<light>
0.9 <light> on   # trailing comment
[intent command.text]
0.95 (text|message)( to)? {number=\\+?[\\d(][\\d ()-]*\\d}(?: {subject})?
"""


class LexiconTest(unittest.TestCase):
    def test_reads_words_values_and_phrases(self):
        lexicon = parse(SAMPLE)
        self.assertEqual(["flashlight", "flash light", "torch"], lexicon.words["light"])
        self.assertEqual({"one": 1.0, "a couple": 2.0}, lexicon.values["number"])
        self.assertEqual(["command.text", "device.torch.on"], lexicon.intents)
        self.assertEqual(0.9, lexicon.phrases["device.torch.on"][1].confidence)
        self.assertEqual("<light> on", lexicon.phrases["device.torch.on"][1].pattern)

    def test_reads_cards(self):  # Lexicon.CardText; the first language with a card keeps it
        lexicon = parse("[card a]\nsays: One\nslot subject: duration\nexample: set {subject}\nexample: go")
        card = lexicon.cards["a"]
        self.assertEqual(("One", {"subject": "duration"}, ["set {subject}", "go"]), (card.says, card.kinds, card.examples))
        merged = parse("[card a]\nsays: Eins\nexample: eins").merge(lexicon)
        self.assertEqual("Eins", merged.cards["a"].says)
        for bad in ("[card a]\nsays: One\nshows: one", "[card a]\nsays:"):
            with self.assertRaises(LexiconError):
                parse(bad)

    def test_finds_slot_names(self):
        lexicon = parse(SAMPLE)
        self.assertEqual(["number", "subject"], lexicon.phrases["command.text"][0].slots)
        self.assertEqual(["number", "subject"], lexicon.slots)

    def test_rejects_broken_lines(self):
        for text in ["one = 1", "[values x]\nfive = many", "[intent x]\nhigh open it", "[intent x]\n1.5 a"]:
            with self.assertRaises(LexiconError, msg=text):
                parse(text)

    def test_merge_keeps_the_first_language_on_conflicts(self):
        device = parse("[values number]\nuna = 1\n[intent x]\n0.9 abre")
        english = parse("[values number]\none = 1\nuna = 9\n[intent x]\n0.9 open")
        merged = device.merge(english)
        self.assertEqual({"una": 1.0, "one": 1.0}, merged.values["number"])
        self.assertEqual(["abre", "open"], [p.pattern for p in merged.phrases["x"]])
