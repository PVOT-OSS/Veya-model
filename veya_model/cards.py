# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Action cards: the text the action encoder reads for one action (docs/contract.md).

    action: command.timer
    says: Set a timer
    slots: subject (duration)
    examples: set a timer for {subject} | {subject} timer | count down from {subject}

Veya builds every card on the phone with `ActionCards.kt`, for its own actions from the lexicon's `[card]`
sections and for the actions apps declare through the SDK. This module mirrors that builder rule for rule,
so the model trains on the bytes the phone will show it (tested against Veya's golden files):

- Text: runs of space, tab, line feed, vertical tab, form feed and carriage return become one space;
  leading and trailing spaces go.
- Examples: also lowercased, `’` becomes `'`; empty ones, ones with `|`, and repeats are dropped; at most
  `MAX_EXAMPLES` are kept, in their order. `{slot}` marks where a slot's value goes.
- Slot kinds outside `KINDS` become `text`; a card without slots says `slots: none`.
- Built-in cards take the slots their intent's phrases capture, in order of first appearance, and are sorted
  by id. Sections whose phrases belong to another action (`CARD_OF`) have no card of their own.

There is no `none` card: a request that fits no card scores below the calibrated `none` score
(`calibration.py`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from veya_model.lexicon import Lexicon
from veya_model.matcher import Matcher, slot_end

NONE = "none"  # not a card: the answer when no card fits
TEXT = "text"
KINDS = frozenset({TEXT, "number", "duration", "time", "date", "person", "place"})
MAX_EXAMPLES = 10
APP_ACTIONS = "actions.intent."  # cards for the built-in intents installed apps declare, not Veya's own

# Handlers and sections that answer with another action's card (ActionCardsTest.PHRASES_ONLY, PHRASES_OF):
# the address emailer shares compose.email's phrases, the messages sections only help read their handler's.
CARD_OF = {
    "compose.email.address": "compose.email",
    "context.vocabulary.messages": "context.vocabulary",
    "summary.context.messages": "summary.context",
}

_WHITESPACE = re.compile("[ \t\n\u000b\f\r]+")
PLACEHOLDER = re.compile(r"\{([a-z][a-zA-Z0-9]*)\}")


def card_action(intent: str) -> str:
    """The card an intent's requests belong to."""
    return CARD_OF.get(intent, intent)


@dataclass(frozen=True)
class Card:
    action: str
    says: str
    slots: tuple[tuple[str, str], ...]  # name, kind
    examples: tuple[str, ...]

    @property
    def text(self) -> str:
        """`ActionCard.text`: four lines, no line break at the end."""
        slots = ", ".join(f"{n} ({k})" for n, k in self.slots) or "none"
        return f"action: {self.action}\nsays: {self.says}\nslots: {slots}\nexamples: {' | '.join(self.examples)}"

    def with_kind(self, slot: str, kind: str) -> Card:
        """This card with [slot]'s kind replaced: a hard negative that differs only in what a slot holds."""
        return Card(self.action, self.says, tuple((n, kind if n == slot else k) for n, k in self.slots), self.examples)

    def to_json(self) -> dict:
        return {
            "action": self.action,
            "says": self.says,
            "slots": [{"name": n, "kind": k} for n, k in self.slots],
            "examples": list(self.examples),
            "text": self.text,
        }


def clean(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip(" ")


def card(action: str, says: str, slots: Iterable[tuple[str, str]], examples: Iterable[str]) -> Card:
    """`ActionCards.card`: the one way to build a card, for built-in and app actions alike."""
    kept: list[str] = []
    for example in examples:
        e = clean(example).lower().replace("’", "'")
        if e and "|" not in e and e not in kept:
            kept.append(e)
    return Card(
        clean(action),
        clean(says),
        tuple((clean(n), k if k in KINDS else TEXT) for n, k in slots),
        tuple(kept[:MAX_EXAMPLES]),
    )


def phrase_slots(lexicon: Lexicon, intent: str) -> list[str]:
    """`Lexicon.slots`: the slots [intent]'s phrases capture, in order of first appearance."""
    names: list[str] = []
    for phrase in lexicon.phrases.get(intent, ()):
        pattern = phrase.pattern
        for index, char in enumerate(pattern):
            if char != "{" or slot_end(pattern, index) < 0:
                continue
            name = re.match(r"[^=}]*", pattern[index + 1 :]).group(0)
            if name not in names:
                names.append(name)
    return names


def built_in(lexicon: Lexicon) -> list[Card]:
    """`ActionCards.builtIn`: a card for every `[card]` section but an app action's, sorted by id."""
    return [of_lexicon(lexicon, a) for a in sorted(lexicon.cards) if not a.startswith(APP_ACTIONS)]


def of_lexicon(lexicon: Lexicon, action: str) -> Card:
    """`ActionCards.ofLexicon`: the card of [lexicon]'s `[card]` section for [action]."""
    text = lexicon.cards[action]
    slots = [(n, text.kinds.get(n, TEXT)) for n in phrase_slots(lexicon, action)]
    return card(action, text.says, slots, text.examples)


def cards(matcher: Matcher) -> list[Card]:
    """Veya's built-in cards for the lexicon [matcher] reads."""
    return built_in(matcher.lexicon)


def join(built: Sequence[Card]) -> str:
    """`ActionCards.join`: cards separated by a blank line, ending with a line break (the golden files)."""
    return "\n\n".join(c.text for c in built) + "\n"


def placeholders(example: str) -> list[str]:
    return PLACEHOLDER.findall(example)
