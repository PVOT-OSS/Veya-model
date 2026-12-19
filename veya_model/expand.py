# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Turns each phrase of Veya's lexicon into concrete sentences labelled with intent and slot spans.

A phrase's expanded regex is walked with a seeded random generator: literals are copied, one branch of
each alternation is taken, optional parts are kept or dropped, character classes give characters they
accept. Slots are filled from a `SlotValues` provider (placeholders for now; real generators are the
next roadmap step) when a value fits the slot's own regex, or else by walking that regex too.

Every sentence is then refereed by the matcher: it is kept only when Veya would resolve it to the same
intent with the same slot values, and its spans come from that match. Anything else is dropped and
counted by reason, so the data can never claim what Veya would not do.

    python3 -m veya_model.expand --per-phrase 20 --seed 1 --out data/generated/sample.jsonl
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import random
import sys
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from re import _constants as sre
from re import _parser as sre_parse

from veya_model import javaregex
from veya_model.lexicon import load
from veya_model.matcher import ANY, HELPERS, Matcher, Phrase

ROOT = Path(__file__).resolve().parent.parent

# Lexicon sections no sentence is generated for, and why.
NOT_GENERATED = dict(HELPERS)
# Handlers that answer only phrases capturing a slot; other phrases of their section can't be theirs.
NEEDS_SLOT = {"compose.email.address": "to"}  # only a typed address in {to} makes an email the address one
# Intents whose few phrases fill slots in thousands of ways: more sentences per phrase, so the tagger sees each slot
# often enough to learn it from its place ("convert 5 km to miles" read no target with 40).
MORE_SENTENCES = {"math.convert": 5}

_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_PREFERRED = _LETTERS + "0123456789 "
_WORDS = ("my", "phone", "now", "the", "level", "today", "new", "status", "sam", "notes", "42", "7")
_EXTRA_REPEATS = 2


# People, typed addresses and message words for the composing intents. No filler words ("please", "can
# you"), no words the phrases use as separators ("about", "that", "to say") and no closing punctuation,
# which normalising would drop.
_NAMES = ("sam", "sam lee", "mom", "alex roy", "priya", "dad")
_ADDRESSES = ("sam@example.com", "pat@example.org", "alex.roy@mail.example.net")
_TOPICS = ("the meeting tomorrow", "lunch", "the report", "friday's trip", "the budget")
_BODIES = ("i'll be late", "see you at noon", "the slides are ready", "running ten minutes behind", "call me back")

# Places for the map. The tagger reads a place it never saw whole only if "the" has been followed by many kinds of
# place, not a dozen. Never the airport, a museum, zoo, stadium, aquarium, city centre or central park: those are
# evaluation-only checks (data/checks/phone.toml, data/checks/slots.toml).
_PLACE_KINDS = (
    "station", "train station", "bus station", "subway station", "ferry terminal", "hospital", "clinic", "pharmacy",
    "dentist", "gas station", "charging station", "parking lot", "mall", "supermarket", "grocery store", "market",
    "bakery", "cafe", "coffee shop", "restaurant", "pizza place", "hotel", "motel", "gym", "swimming pool", "cinema",
    "movie theater", "theater", "concert hall", "school", "university", "post office", "bank", "atm", "police station",
    "fire station", "town hall", "courthouse", "embassy", "church", "mosque", "temple", "synagogue", "beach", "lake",
    "harbor", "pier", "bridge", "castle", "campsite", "playground", "bookstore", "hardware store", "pet store",
    "car wash", "office", "warehouse",
)
_PLACE_DETERMINERS = ("the ", "the nearest ", "the closest ", "a ", "")
_PLACE_NAMES = (
    "times square", "golden gate bridge", "union station", "big ben", "niagara falls", "the louvre",
    "the colosseum", "piccadilly circus", "taj mahal", "marina bay", "mount fuji", "the white house",
    "home", "work",
)
_PLACES = tuple(d + kind for d in _PLACE_DETERMINERS for kind in _PLACE_KINDS) + _PLACE_NAMES

# Units of one kind convert into each other (Veya checks that they do), with an amount on the source side.
_UNIT_KINDS = (
    "unit.length", "unit.mass", "unit.volume", "unit.area", "unit.speed", "unit.data", "unit.time",
    "unit.temperature.zero",
)
_AMOUNTS = ("2", "3", "5", "8", "10", "12", "20", "25", "40", "50", "100", "250", "0.5", "1.5", "2.5")
_KILOMETRE = 1000.0
_MILE = 1609.344


@functools.cache
def conversions(root: Path = ROOT) -> tuple[Mapping[str, str], ...]:
    """Every conversion between two different units of one kind in the lexicon, each with an amount: every unit is on
    both sides, so the tagger learns a slot from its place in the request, not from the unit. Never kilometres to
    miles: "convert 5 km to miles" is a phone check (data/checks/phone.toml)."""
    values = load(root / "data/lexicon/en.lex").values
    rng = random.Random("conversions")
    out = []
    for kind in _UNIT_KINDS:
        sizes = values[kind]
        for source, target in itertools.permutations(sorted(sizes), 2):
            if sizes[source] == sizes[target] or (sizes[source], sizes[target]) == (_KILOMETRE, _MILE):
                continue
            out.append({"source": f"{rng.choice(_AMOUNTS)} {source}", "target": target})
    return tuple(out)


class SlotValues:
    """Placeholder slot values: a few safe, generic values per slot, chosen to pass Veya's checks.

    Override `bundle` (or the tables) to plug in real generators. `bundle(intent, rng)` returns, for
    one sentence, candidate values per slot; values that don't fit a slot's regex are ignored.
    """

    DEFAULT: Mapping[str, Sequence[str]] = {
        "subject": ("something",),
        "app": ("maps", "camera", "notes"),
        "query": ("milk", "jazz", "dinner plans"),
        "number": ("555 0100", "5551234", "+1 555 123 4567"),
    }
    BY_INTENT: Mapping[str, Mapping[str, Sequence[str]]] = {
        "app.open": {"app": ("camera", "maps", "calculator", "clock")},
        "command.timer": {"subject": ("10 minutes", "an hour and a half", "five minutes", "30 seconds")},
        "command.alarm": {"subject": ("7am", "6:30", "6:30 am", "8 pm")},
        "command.alarms": {"subject": ("for tomorrow", "for today")},
        # Never "the airport": "navigate to the airport" is a phone check (data/checks/phone.toml), never trained on.
        "command.map": {
            "subject": (
                "the station", "the eiffel tower", "coffee", "the nearest pharmacy", "the hospital", "my office",
                "the nearest gas station", "the mall", "the public library", "city hall", "the beach", "the bus stop",
            )
        },
        "command.web": {"subject": ("kotlin flows", "pasta recipes", "train times")},
        "command.play": {"subject": ("some jazz", "lo-fi beats", "rain sounds")},
        "command.link": {"subject": ("example.org", "example.org/docs", "https://example.com")},
        "command.photo": {"subject": ("of the sunset", "of the garden")},
        "command.video": {"subject": ("of the garden", "of the match")},
        "command.audio": {"subject": ("of the meeting", "of the lecture")},
        "command.event": {
            "subject": ("dinner tomorrow at 8pm", "lunch with alex tomorrow at 1pm", "dentist on friday at 9am")
        },
        "command.call": {"subject": ("555 0100", "+1 555 123 4567")},
        "command.call.contact": {"subject": ("sam lee", "mom", "alex")},
        "command.text.contact": {"subject": ("mom saying hi", "sam lee", "alex running late")},
        "command.text": {"subject": ("running late", "on my way")},
        "math.calculate": {"subject": ("18% of 240", "2 + 2", "seven times six", "square root of 81")},
        "date.until": {"subject": ("christmas", "halloween", "the 25th of december")},
        "date.which": {"subject": ("3 weeks from now", "halloween", "christmas eve")},
        "calendar.day": {"subject": ("tomorrow", "today", "friday")},
        "context.vocabulary": {"subject": ("sam", "groceries"), "app": ("messages", "notes")},
        "context.vocabulary.messages": {"subject": ("sam", "alex")},
        "compose.email": {"to": _NAMES, "about": _TOPICS, "body": _BODIES},
        "compose.email.address": {"to": _ADDRESSES, "about": _TOPICS, "body": _BODIES},
        "compose.message": {"to": _NAMES, "body": _BODIES},
        "compose.reply": {"to": _NAMES, "body": _BODIES},
        # Pasted text: never starting with a word the request itself may end with ("this", "for me").
        "summary.text": {
            "text": (
                "the meeting moved to friday. bring the slides",
                "we shipped the release on monday. the next one is due in march",
                "rain is expected all weekend. the match may be cancelled",
                "council approved the park budget. work starts in spring",
            )
        },
        "context.signals": {"app": ("messages", "notes", "sam", "my shopping list", "signal")},
        "me.relation": {"relation": ("mom", "brother", "boss", "dentist", "best friend", "office")},
        "me.relation.save": {
            "relation": ("mom", "brother", "boss", "dentist", "best friend", "office"),
            "value": ("sam lee", "jane doe", "12 main st", "555 0100", "alex roy"),
        },
        "summary.context": {"subject": ("sam", "the trip", "groceries"), "app": ("signal", "keep")},
        "summary.context.messages": {"subject": ("sam", "mom", "alex roy")},
        # Queries never start with an article (the phrases drop it) and connected apps are not declared
        # types (a type makes it context.vocabulary's).
        "search.phone": {
            "query": ("milk", "dinner plans", "dentist", "sam lee", "wifi password", "jazz"),
            "app": ("contacts", "calendar", "apps", "settings", "spotify", "keep"),
        },
    }
    # Values that only make sense together (Veya checks that the units convert). A unit is on both sides somewhere,
    # so a slot is learned from its place in the request, not from the unit; never km to miles, which is a phone
    # check (data/checks/phone.toml).
    JOINT: Mapping[str, Sequence[Mapping[str, str]]] = {
        "math.convert": (
            {"source": "5 miles", "target": "km"},
            {"source": "212 f", "target": "celsius"},
            {"source": "100 km/h", "target": "mph"},
            {"source": "a liter", "target": "cups"},
            {"source": "8 km", "target": "feet"},
            {"source": "60 mph", "target": "km/h"},
            {"source": "30 celsius", "target": "fahrenheit"},
            {"source": "3 cups", "target": "liters"},
            {"source": "70 kg", "target": "pounds"},
            {"source": "6 feet", "target": "meters"},
            {"source": "2 gallons", "target": "liters"},
            {"source": "12 inches", "target": "cm"},
        ),
    }
    # Runtime lists a connected app would declare.
    LISTS: Mapping[str, Sequence[str]] = {
        "types": ("messages", "texts", "notes", "memos", "chats"),
        "flags": ("unread", "new"),
    }

    # Generated values beside the tables, for sentences only: hard negatives and asking swap in values from the
    # tables, which hundreds of places and conversions would crowd out.
    MORE: Mapping[str, Mapping[str, Sequence[str]]] = {"command.map": {"subject": _PLACES}}

    def bundle(self, intent: str, rng: random.Random) -> dict[str, Sequence[str]]:
        values = {**self.DEFAULT, **self.BY_INTENT.get(intent, {})}
        for name, more in self.MORE.get(intent, {}).items():
            values[name] = (*values.get(name, ()), *more)
        if intent in self.JOINT:
            joint = (*self.JOINT[intent], *(conversions() if intent == "math.convert" else ()))
            values.update({k: (v,) for k, v in rng.choice(joint).items()})
        return values

    def lists(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in self.LISTS.items()}


@dataclass(frozen=True)
class Sentence:
    text: str
    intent: str
    slots: tuple[tuple[str, int, int, str], ...]  # name, start, end, value

    def to_json(self) -> dict:
        return {
            "text": self.text,
            "intent": self.intent,
            "slots": [{"name": n, "start": s, "end": e, "value": v} for n, s, e, v in self.slots],
        }


@dataclass
class Report:
    kept: Counter = field(default_factory=Counter)
    dropped: Counter = field(default_factory=Counter)  # (intent, reason)
    repeats: Counter = field(default_factory=Counter)

    def drops(self, intent: str) -> dict[str, int]:
        return {r: n for (i, r), n in sorted(self.dropped.items()) if i == intent}


class _Impossible(Exception):
    """This branch of the pattern cannot produce text, e.g. an empty list's `(?!)`."""


class _Walker:
    """Produces one string a parsed pattern accepts, filling slot groups through [fill]."""

    def __init__(self, rng: random.Random, slots: Mapping[int, str], fill):
        self.rng = rng
        self.slots = slots
        self.fill = fill

    def walk(self, items) -> str:
        return "".join(self.node(op, av) for op, av in items)

    def node(self, op, av) -> str:
        rng = self.rng
        if op is sre.LITERAL:
            return chr(av)
        if op is sre.NOT_LITERAL:
            return rng.choice([c for c in _LETTERS if ord(c) != av])
        if op is sre.ANY:
            return rng.choice(_LETTERS)
        if op is sre.IN:
            return self.char(av)
        if op is sre.AT:
            return ""
        if op is sre.BRANCH:
            options = list(av[1])
            rng.shuffle(options)
            for option in options:
                try:
                    return self.walk(option)
                except _Impossible:
                    continue
            raise _Impossible
        if op is sre.SUBPATTERN:
            group, _, _, inner = av
            if group in self.slots:
                return self.fill(self.slots[group], inner, self)
            return self.walk(inner)
        if op is sre.ATOMIC_GROUP:
            return self.walk(av)
        if op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
            low, high, inner = av
            top = low + _EXTRA_REPEATS if high is sre.MAXREPEAT else min(high, low + _EXTRA_REPEATS)
            if len(inner) == 1 and inner[0][0] in (sre.IN, sre.ANY):
                return self.run(inner[0], low, top)
            return "".join(self.walk(inner) for _ in range(rng.randint(low, top)))
        if op is sre.ASSERT_NOT and not av[1]:
            raise _Impossible  # (?!) never matches
        if op in (sre.ASSERT, sre.ASSERT_NOT):
            return ""
        raise javaregex.UnsupportedRegex(f"Cannot generate from {op}")

    def char(self, items, pool: str = _PREFERRED) -> str:
        extra = "".join(chr(av) for op, av in items if op is sre.LITERAL and chr(av).isprintable())
        accepted = [c for c in dict.fromkeys(pool + extra) if _accepts(items, c)]
        if not accepted:
            raise _Impossible
        letters = [c for c in accepted if c in _LETTERS]
        return self.rng.choice(letters if letters and self.rng.random() < 0.8 else accepted)

    def run(self, node, low: int, top: int) -> str:
        """A repeated character class: a word or two where the class allows, else characters."""
        op, av = node
        items = av if op is sre.IN else [(sre.NEGATE, None), (sre.LITERAL, 10)]
        if low == 0 and self.rng.random() < 0.5:
            return ""
        words = [w for w in _WORDS if all(_accepts(items, c) for c in w) and len(w) >= low]
        if words and self.rng.random() < 0.8:
            text = self.rng.choice(words)
            if _accepts(items, " "):  # a free-text run: keep it apart from what surrounds it
                text = f" {text} "
            return text
        return "".join(self.char(items, _PREFERRED.strip()) for _ in range(self.rng.randint(max(low, 1), top)))


def _accepts(items, char: str) -> bool:
    code = ord(char)
    negate = False
    hit = False
    for op, av in items:
        if op is sre.NEGATE:
            negate = True
        elif op is sre.LITERAL:
            hit = hit or code == av
        elif op is sre.RANGE:
            hit = hit or av[0] <= code <= av[1]
        elif op is sre.CATEGORY:
            hit = hit or _category(av, char)
    return hit != negate


def _category(category, char: str) -> bool:
    ascii_char = char.isascii()
    checks = {
        sre.CATEGORY_DIGIT: ascii_char and char.isdigit(),
        sre.CATEGORY_SPACE: char in " \t\n\r\f\v",
        sre.CATEGORY_WORD: ascii_char and (char.isalnum() or char == "_"),
    }
    negated = {
        sre.CATEGORY_NOT_DIGIT: sre.CATEGORY_DIGIT,
        sre.CATEGORY_NOT_SPACE: sre.CATEGORY_SPACE,
        sre.CATEGORY_NOT_WORD: sre.CATEGORY_WORD,
    }
    if category in negated:
        return not checks[negated[category]]
    return checks.get(category, False)


class Expander:
    """Generates labelled sentences for the intents of [matcher], refereed by it."""

    def __init__(self, matcher: Matcher, values: SlotValues | None = None, seed: int = 0):
        self.matcher = matcher
        self.values = values or SlotValues()
        self.seed = seed
        self.report = Report()

    def intents(self, per_phrase: int) -> Iterator[Sentence]:
        for intent in self.matcher.intents:
            yield from self.intent(intent, per_phrase)

    def intent(self, intent: str, per_phrase: int) -> Iterator[Sentence]:
        for phrase in self.matcher.phrases[intent]:
            if intent in NEEDS_SLOT and NEEDS_SLOT[intent] not in phrase.slots:
                continue
            yield from self.phrase(phrase, self.count(intent, per_phrase))

    @staticmethod
    def count(intent: str, per_phrase: int) -> int:
        return per_phrase * MORE_SENTENCES.get(intent, 1)

    def phrase(self, phrase: Phrase, count: int) -> Iterator[Sentence]:
        """Up to [count] distinct sentences from [phrase], trying at most three times as often."""
        rng = random.Random(f"{self.seed}/{phrase.intent}/{phrase.index}")
        parsed = sre_parse.parse(javaregex.translate(phrase.regex), sre_parse.SRE_FLAG_ASCII)
        slots = {gid: name for name, gid in parsed.state.groupdict.items()}
        seen: set[str] = set()
        for _ in range(count * 3):
            if len(seen) >= count:
                break
            sentence, reason = self._one(phrase, parsed, slots, rng)
            if sentence is None:
                self.report.dropped[(phrase.intent, reason)] += 1
            elif sentence.text in seen:
                self.report.repeats[phrase.intent] += 1
            else:
                seen.add(sentence.text)
                self.report.kept[phrase.intent] += 1
                yield sentence

    def _one(self, phrase: Phrase, parsed, slots, rng) -> tuple[Sentence | None, str]:
        bundle = self.values.bundle(phrase.intent, rng)
        expected: dict[str, str] = {}

        def fill(name: str, inner, walker: _Walker) -> str:
            pattern = javaregex.compile(phrase.slot_regex[name])
            fitting = [v for v in bundle.get(name, ()) if pattern.fullmatch(v)]
            if fitting:
                value = rng.choice(fitting)
            elif phrase.slot_regex[name] == ANY:
                value = rng.choice(_WORDS)
            else:
                value = walker.walk(inner)
            if value.strip():
                expected[name] = value.strip()
            return value

        try:
            raw = _Walker(rng, slots, fill).walk(parsed)
        except _Impossible:
            return None, "impossible"
        text = self.matcher.normalize(raw)
        if not text:
            return None, "empty"
        if self.matcher.normalize(text) != text:
            return None, "unstable"
        found = self.matcher.resolve(text)
        if found.kind == "none":
            return None, "no match"
        if found.kind == "ambiguous":
            return None, "ambiguous"
        if found.intent != phrase.intent:
            return None, f"is {found.intent}"
        if dict(found.match.slots) != expected:
            return None, "slots differ"
        spans = tuple(
            sorted((name, *found.match.spans[name], value) for name, value in found.match.slots.items())
        )
        return Sentence(text, phrase.intent, tuple(sorted(spans, key=lambda s: s[1]))), ""


def expander(root: Path = ROOT, values: SlotValues | None = None, seed: int = 0) -> Expander:
    """An expander over the committed English lexicon, with [values]' runtime lists."""
    values = values or SlotValues()
    matcher = Matcher(load(root / "data/lexicon/en.lex"), lists=values.lists())
    return Expander(matcher, values, seed)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m veya_model.expand", description=__doc__.split("\n")[0])
    parser.add_argument("--per-phrase", type=int, default=20, help="sentences per phrase (at most)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "data/generated/sample.jsonl")
    args = parser.parse_args(argv)

    gen = expander(seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for sentence in gen.intents(args.per_phrase):
            out.write(json.dumps(sentence.to_json(), ensure_ascii=False) + "\n")

    report = gen.report
    width = max(len(i) for i in gen.matcher.intents)
    print(f"{'intent':<{width}}  kept  dropped  repeats  why dropped")
    for intent in gen.matcher.intents:
        drops = report.drops(intent)
        why = ", ".join(f"{reason} {n}" for reason, n in drops.items())
        print(
            f"{intent:<{width}}  {report.kept[intent]:>4}  {sum(drops.values()):>7}  "
            f"{report.repeats[intent]:>7}  {why}"
        )
    for intent, why in {**NOT_GENERATED, **gen.matcher.skipped}.items():
        print(f"{intent:<{width}}  skipped: {why}")
    print(
        f"total: {sum(report.kept.values())} kept, {sum(report.dropped.values())} dropped, "
        f"{sum(report.repeats.values())} repeats -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
