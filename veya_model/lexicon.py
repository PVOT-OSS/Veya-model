# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Reads Veya's lexicon files (`lexicon/<language>.lex`), the source of our intents and slots.

The format matches Veya's `Lexicon.kt`; one entry per line, `#` starts a comment:

    [words name]     one word or phrase per line, or several separated by `|`
    [values name]    `word = number` per line
    [intent id]      `confidence pattern` per line
    [card id]        `says: name`, `slot name: kind` and `example: request` lines

In patterns, `<name>` is any word of a list and `{slot}` / `{slot=regex}` captures a slot.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_SLOT = re.compile(r"\{([a-z][a-zA-Z0-9]*)(?:=|\})")


@dataclass(frozen=True)
class Phrase:
    intent: str
    confidence: float
    pattern: str

    @property
    def slots(self) -> list[str]:
        """Slot names this phrase captures, in order of appearance."""
        return _SLOT.findall(self.pattern)


@dataclass
class CardText:
    """What a `[card id]` section says about an action (Veya's `Lexicon.CardText`)."""

    says: str = ""
    kinds: dict[str, str] = field(default_factory=dict)
    examples: list[str] = field(default_factory=list)


@dataclass
class Lexicon:
    words: dict[str, list[str]] = field(default_factory=dict)
    values: dict[str, dict[str, float]] = field(default_factory=dict)
    phrases: dict[str, list[Phrase]] = field(default_factory=dict)
    cards: dict[str, CardText] = field(default_factory=dict)

    @property
    def intents(self) -> list[str]:
        return sorted(self.phrases)

    @property
    def slots(self) -> list[str]:
        return sorted({slot for phrases in self.phrases.values() for p in phrases for slot in p.slots})

    def merge(self, other: Lexicon) -> Lexicon:
        """`self` with `other` added; `self` wins on conflicts, like Veya's device-language-first merge."""
        merged = Lexicon(
            {k: list(v) for k, v in self.words.items()},
            {k: dict(v) for k, v in self.values.items()},
            {k: list(v) for k, v in self.phrases.items()},
            dict(self.cards),
        )
        for name, words in other.words.items():
            target = merged.words.setdefault(name, [])
            target.extend(w for w in words if w not in target)
        for name, table in other.values.items():
            target = merged.values.setdefault(name, {})
            for word, value in table.items():
                target.setdefault(word, value)
        for intent, phrases in other.phrases.items():
            merged.phrases.setdefault(intent, []).extend(phrases)
        for intent, card in other.cards.items():
            merged.cards.setdefault(intent, card)
        return merged


class LexiconError(ValueError):
    pass


def parse(text: str) -> Lexicon:
    lexicon = Lexicon()
    kind = name = None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            header = line[1:-1].split()
            if len(header) != 2:
                raise LexiconError(f"Line {number}: expected [kind name]")
            kind, name = header
            if kind == "words":
                lexicon.words.setdefault(name, [])
            elif kind == "values":
                lexicon.values.setdefault(name, {})
            elif kind == "card":
                lexicon.cards.setdefault(name, CardText())
            elif kind != "intent":
                raise LexiconError(f"Line {number}: unknown section kind {kind!r}")
            continue
        if kind == "words":
            for word in (w.strip() for w in line.split("|")):
                if word and word not in lexicon.words[name]:
                    lexicon.words[name].append(word)
        elif kind == "values":
            word, _, value = line.rpartition("=")
            try:
                lexicon.values[name].setdefault(word.strip(), float(value))
            except ValueError as error:
                raise LexiconError(f"Line {number}: expected word = number") from error
        elif kind == "card":
            key, colon, value = line.partition(":")
            key, value = key.strip(), value.strip()
            if not colon or not value:
                raise LexiconError(f"Line {number}: expected key: value")
            card = lexicon.cards[name]
            if key == "says":
                card.says = value
            elif key == "example":
                card.examples.append(value)
            elif key.startswith("slot "):
                card.kinds[key.removeprefix("slot ").strip()] = value
            else:
                raise LexiconError(f"Line {number}: a card has says, slot and example lines")
        elif kind == "intent":
            confidence, _, pattern = line.partition(" ")
            try:
                score = float(confidence)
            except ValueError as error:
                raise LexiconError(f"Line {number}: expected confidence then pattern") from error
            if not 0.0 <= score <= 1.0:
                raise LexiconError(f"Line {number}: confidence must be within 0..1")
            lexicon.phrases.setdefault(name, []).append(Phrase(name, score, pattern.strip()))
        else:
            raise LexiconError(f"Line {number}: entry outside a section")
    return lexicon


def load(path: Path) -> Lexicon:
    return parse(path.read_text(encoding="utf-8"))
