# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""A Python reference of how Veya turns text into an intent, the referee for every generated sentence.

It mirrors, file by file, Veya's Kotlin at the commit pinned in `veya.toml`:

- `Lexicon.kt` `expand()`: `<list>` becomes an alternation of the list's words, longest first and
  escaped; `{slot}` a lazy named group `.+?`; `{slot=regex}` a named group around the expanded regex.
- `Requirements.kt`: words a phrase cannot match without, checked before the regex.
- `Utterance.kt`: lowercase, curly apostrophes to straight, wake words dropped at the start, fillers
  dropped anywhere, whitespace collapsed, punctuation trimmed from the edges.
- `PatternMatcher.kt`: the whole normalised text must match; per intent, the phrase with the highest
  confidence wins and the earlier one on ties; slot values are trimmed and empty ones dropped.
- `IntentEngine.kt`: matches below 0.6 are ignored; when another intent is within 0.1 of the best,
  the result is ambiguous. Confidences are 32-bit floats, as in Kotlin.

Phrases are only half of Veya's decision: some handlers also check the slot values (is it arithmetic,
a date, a phone number?). `HANDLER_CHECKS` lists them; the cheap, exact ones are mirrored here, the
rest are documented in `docs/matcher.md` and can be emulated with `resolve(..., veto=...)`.
"""

from __future__ import annotations

import functools
import re
import struct
import unicodedata
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from veya_model import javaregex
from veya_model.lexicon import Lexicon, load
from veya_model.units import Units

ANY = ".+?"
NEVER = "(?!)"
_NAME = re.compile(r"[a-z@][a-z0-9.]*")
_SLOT = re.compile(r"[a-z][a-zA-Z0-9]*")

ACCEPT_THRESHOLD = 0.6
AMBIGUITY_MARGIN = 0.1

# Handler groups in the order Veya registers them (`AssistantModule.kt`: `DeviceHandlers`,
# `CapabilityCommands`, `ContextHandlers`, `PhoneSearch`, `QuickReplyHandler`), as Veya's tests build
# engines from them. The order breaks ties between candidates of equal confidence.
DEVICE_INTENTS = (
    "device.battery",
    "device.torch.on",
    "device.torch.off",
    "app.open",
    "device.find",
    "settings.open",
    "time.now",
    "date.today",
    "device.info",
    "math.calculate",
    "math.convert",
    "date.until",
    "date.which",
    "calendar.next",
    "calendar.day",
    "writer.answer",
    "talk.greeting",
    "talk.thanks",
    "talk.identity",
    "talk.help",
    "talk.wellbeing",
    "talk.goodbye",
    "talk.compliment",
    "talk.complaint",
)
CAPABILITY_INTENTS = (
    "command.timer",
    "command.alarm",
    "command.alarms",
    "command.map",
    "command.web",
    "command.play",
    "command.link",
    "command.event",
    "command.call",
    "command.text",
    "command.photo",
    "command.video",
    "command.audio",
    "command.call.contact",
    "command.text.contact",
    "compose.message",
    "compose.email",
    "compose.email.address",
    "me.name",
    "me.number",
    "me.email",
    "me.relation",
    "me.relation.save",
)
CONTEXT_INTENTS = (
    "context.vocabulary",
    "context.vocabulary.messages",
    "summary.text",
    "summary.context",
    "summary.context.messages",
    "context.signals",
)
SEARCH_INTENTS = ("search.phone",)
REPLY_INTENTS = ("compose.reply",)
# Intents not listed here follow, sorted.
VEYA_ORDER = DEVICE_INTENTS + CAPABILITY_INTENTS + CONTEXT_INTENTS + SEARCH_INTENTS + REPLY_INTENTS

# Lexicon sections that are not intents of their own: `command.app` splits "… in <app>" off a subject.
HELPERS = {
    "command.app": "splits a trailing app name off a command's subject; never resolved alone",
    "follow.up": "changes the action Veya just ran (FollowUps.kt); never resolved alone",
}

# Handlers with an id of their own that match another section's phrases. `EmailCommand.both` registers
# two emailers on compose.email's phrases: one for contacts' names, one for typed addresses.
SHARED_PHRASES = {"compose.email.address": "compose.email"}

# Lists Veya fills at runtime instead of from the lexicon.
PAGES = "pages"  # the words of every settings page OpenSettingsHandler knows
SETTINGS_PAGES = (
    "wifi bluetooth display sound battery location notifications apps storage security accessibility "
    "date language network airplane"
).split()
SCOPES = "scopes"  # the words of every place PhoneSearchHandler can narrow a search to
SEARCH_SCOPES = ("apps", "settings", "contacts", "calendar", "connected")  # SearchScope entries
RUNTIME_LISTS = (
    "types",  # words connected apps declare (VocabularyPhrases.kt)
    "flags",
    "capability.app",  # installed apps' App Actions (AppCapabilityHandler.kt)
    "capability.inventory.feature",
    "shortcut.app",  # installed apps' shortcuts (AppShortcutHandler.kt)
    "shortcut.label",
)
_PAGE_WORDS = "settings.page."
_SCOPE_WORDS = "search.source."
_MESSAGE_WORDS = "vocabulary.message"

# Handlers built on `VocabularyPhrases.kt`: their own phrases, then (only when a declared type is a
# message word) their messages section's. The first phrase that captures a type, flag or subject wins,
# and Veya answers it under the handler's id; the label here stays the phrase's own section.
VOCABULARY_PHRASES = {
    "context.vocabulary": "context.vocabulary.messages",
    "summary.context": "summary.context.messages",
}
_VOCABULARY_INTENTS = frozenset(VOCABULARY_PHRASES) | frozenset(VOCABULARY_PHRASES.values())
# Handlers that take the first phrase that matches instead of the most confident one.
FIRST_PHRASE = _VOCABULARY_INTENTS | {"summary.text", "context.signals"}

# The platform adds English day and month names to these lists (java.time, Locale.ENGLISH).
_PLATFORM_LISTS = {
    "weekday": "monday tuesday wednesday thursday friday saturday sunday mon tue wed thu fri sat sun",
    "month": "january february march april may june july august september october november december "
    "jan feb mar apr jun jul aug sep oct nov dec",
}


def f32(value: float) -> float:
    """[value] rounded to a 32-bit float, like Kotlin's `Float`."""
    return struct.unpack("f", struct.pack("f", value))[0]


def _utf16_length(text: str) -> int:
    """Kotlin's `String.length`: UTF-16 code units, which sorts list words."""
    return len(text.encode("utf-16-le")) // 2


# ---------------------------------------------------------------------------------------------
# Lexicon.kt: phrase templates to regular expressions
# ---------------------------------------------------------------------------------------------


def list_end(pattern: str, start: int) -> int:
    end = pattern.find(">", start)
    if end < 0:
        return -1
    return end if _NAME.fullmatch(pattern[start + 1 : end]) else -1


def slot_end(pattern: str, start: int) -> int:
    depth = 0
    for index in range(start, len(pattern)):
        char = pattern[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                name = pattern[start + 1 : index].split("=", 1)[0]
                return index if _SLOT.fullmatch(name) else -1
    return -1


def alternation(words: Collection[str]) -> str:
    if not words:
        return NEVER
    ordered = sorted(words, key=_utf16_length, reverse=True)
    return "(?:" + "|".join(javaregex.escape(w) for w in ordered) + ")"


def expand(
    pattern: str,
    words: Callable[[str], Collection[str]],
    slots: list[str],
    inner: dict[str, str] | None = None,
) -> str:
    """The Java regex for a phrase template; appends slot names to [slots] like Lexicon.kt.

    [inner] (optional) receives each slot's own expanded regex, for generators.
    """
    out: list[str] = []
    index = 0
    while index < len(pattern):
        char = pattern[index]
        end_list = list_end(pattern, index) if char == "<" else -1
        end_slot = slot_end(pattern, index) if char == "{" else -1
        if end_list > 0:
            out.append(alternation(words(pattern[index + 1 : end_list])))
            index = end_list + 1
        elif end_slot > 0:
            body = pattern[index + 1 : end_slot]
            name = body.split("=", 1)[0]
            regex = expand(body.split("=", 1)[1], words, slots, inner) if "=" in body else ANY
            slots.append(name)
            if inner is not None:
                inner[name] = regex
            out.append(f"(?<{name}>{regex})")
            index = end_slot + 1
        else:
            out.append(char)
            index += 1
    return "".join(out)


# ---------------------------------------------------------------------------------------------
# Requirements.kt: what text must contain before the regex runs
# ---------------------------------------------------------------------------------------------

_QUANTIFIERS = "?*+{"
_SPECIAL = "()[]{}<>\\.*+?^$|"


def requirements(template: str, words: Callable[[str], Collection[str]]) -> list[list[str]]:
    if _has_top_level_alternation(template):
        return []
    required: list[list[str]] = []
    run: list[str] = []

    def flush() -> None:
        literal = "".join(run).strip()
        if literal:
            required.append([literal])
        run.clear()

    index = 0
    while index < len(template):
        char = template[index]
        if char == "\\":
            flush()
            index += 2
        elif char == "(":
            flush()
            end = _closing(template, index, "(", ")")
            if end < 0:
                return required
            if not _optional(template, end + 1):
                options = _alternatives(template[index + 1 : end])
                if options is not None:
                    required.append(options)
            index = end + 1
        elif char == "[":
            flush()
            end = _closing(template, index, "[", "]")
            if end < 0:
                return required
            index = end + 1
        elif char == "<" and list_end(template, index) > 0:
            flush()
            end = list_end(template, index)
            if not _optional(template, end + 1):
                required.append(list(words(template[index + 1 : end])))
            index = end + 1
        elif char == "{":
            slot = slot_end(template, index)
            if slot < 0 and run:
                run.pop()
            flush()
            end = slot if slot > 0 else template.find("}", index)
            if end < 0:
                return required
            index = end + 1
        elif char in "?*+":
            if run:
                run.pop()
            flush()
            index += 1
        elif char in ".^$":
            flush()
            index += 1
        else:
            run.append(char)
            index += 1
    flush()
    return required


def _optional(template: str, at: int) -> bool:
    return at < len(template) and template[at] in _QUANTIFIERS


def _alternatives(group: str) -> list[str] | None:
    body = group[2:] if group.startswith("?:") else group
    if any(c in _SPECIAL and c != "|" for c in body):
        return None
    options = [o.strip() for o in body.split("|")]
    return None if any(not o for o in options) else options


def _closing(template: str, start: int, opening: str, closing: str) -> int:
    depth = 0
    index = start
    while index < len(template):
        char = template[index]
        if char == "\\":
            index += 1
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return -1


def _has_top_level_alternation(template: str) -> bool:
    depth = 0
    index = 0
    while index < len(template):
        char = template[index]
        if char == "\\":
            index += 1
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "|" and depth == 0:
            return True
        index += 1
    return False


def satisfied(required: Collection[Collection[str]], text: str) -> bool:
    return all(any(word in text for word in group) for group in required)


# ---------------------------------------------------------------------------------------------
# Utterance.kt: normalisation
# ---------------------------------------------------------------------------------------------

_WHITESPACE = javaregex.compile(r"\s+")
_EDGE_PUNCTUATION = javaregex.compile(r"^[\p{Punct}\s]+|[\p{Punct}\s]+$")


class Normalizer:
    """Veya's `Utterance.Fillers`: [words] dropped anywhere, [wake] words only at the start."""

    def __init__(self, words: Collection[str] = (), wake: Collection[str] = ()):
        filler = self._alternation(words)
        leading = self._alternation(wake)
        self._fillers = javaregex.compile(rf"\b{filler}\b[,]?") if filler else None
        self._wake = javaregex.compile(rf"^[\p{{Punct}}\s]*{leading}\b[,]?") if leading else None

    @staticmethod
    def _alternation(words: Collection[str]) -> str | None:
        if not words:
            return None
        ordered = sorted(words, key=_utf16_length, reverse=True)
        return "(" + "|".join(javaregex.escape(w) for w in ordered) + ")"

    @classmethod
    def of(cls, lexicon: Lexicon) -> Normalizer:
        return cls(_table(lexicon, "utterance.filler"), _table(lexicon, "utterance.wake", optional=True))

    def __call__(self, text: str) -> str:
        lower = text.lower().replace("’", "'")
        awake = self._wake.sub(" ", lower) if self._wake else lower
        without = self._fillers.sub(" ", awake) if self._fillers else awake
        return _EDGE_PUNCTUATION.sub("", _WHITESPACE.sub(" ", without)).strip()


NO_FILLERS = Normalizer()


# ---------------------------------------------------------------------------------------------
# Phrases, matches and resolutions
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Phrase:
    intent: str
    index: int
    confidence: float  # as a 32-bit float
    template: str
    regex: str  # Java syntax, as Veya compiles it
    slots: tuple[str, ...]
    slot_regex: Mapping[str, str]
    required: tuple[tuple[str, ...], ...]

    @property
    def compiled(self) -> re.Pattern[str]:
        return javaregex.compile(self.regex)

    def may_match(self, text: str) -> bool:
        return satisfied(self.required, text)


@dataclass(frozen=True)
class Match:
    intent: str
    confidence: float
    phrase: int
    text: str  # the normalised text that matched
    slots: Mapping[str, str] = field(default_factory=dict)
    spans: Mapping[str, tuple[int, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class Resolution:
    kind: str  # "matched", "ambiguous" or "none"
    candidates: tuple[Match, ...] = ()

    @property
    def intent(self) -> str | None:
        return self.candidates[0].intent if self.kind == "matched" else None

    @property
    def match(self) -> Match | None:
        return self.candidates[0] if self.kind == "matched" else None


NO_MATCH = Resolution("none")


# ---------------------------------------------------------------------------------------------
# Handler-level checks
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HandlerCheck:
    intent: str
    rule: str
    mirrored: str  # "yes": exactly here; "partial": a cheap part here; "no": not here
    source: str


HANDLER_CHECKS = (
    HandlerCheck(
        "math.calculate",
        "text and subject must look like arithmetic (a digit, an operator symbol or word), the subject "
        "must evaluate, and a bare number needs an asking phrase (confidence >= 0.9)",
        "partial",
        "CalculateHandler.kt, Arithmetic.kt (mightBe is mirrored; evaluation is not)",
    ),
    HandlerCheck(
        "math.convert",
        "source must be an amount and a unit (or a unit), target a unit of the same kind",
        "yes",
        "ConvertHandler.kt, Units.kt (mirrored in units.py)",
    ),
    HandlerCheck("date.until", "subject must parse as a date", "no", "DateMathHandler.kt, Dates.kt"),
    HandlerCheck("date.which", "subject must parse as a date", "no", "DateMathHandler.kt, Dates.kt"),
    HandlerCheck(
        "calendar.day", "subject, when present, must parse as a day", "no", "CalendarHandler.kt, Dates.kt"
    ),
    HandlerCheck(
        "command.call.contact",
        "subject must be a name: it may not start with a digit or +",
        "yes",
        "ContactCommands.kt",
    ),
    HandlerCheck(
        "command.text.contact",
        "subject must be a name: it may not start with a digit or +",
        "yes",
        "ContactCommands.kt",
    ),
    HandlerCheck(
        "compose.message",
        "to, when present, must be a name: it may not start with a digit or + (command.text drafts to numbers)",
        "yes",
        "DraftMessageCommand.kt",
    ),
    HandlerCheck(
        "compose.email",
        "to, when present, must be a name, not an address, and may not start with a digit or +",
        "yes",
        "EmailCommand.kt (contact instance), Addresses.starts",
    ),
    HandlerCheck(
        "compose.email.address",
        "to must start with an email address or a digit or + (a number, answered with how to text it)",
        "yes",
        "EmailCommand.kt (address instance), Addresses.starts",
    ),
    HandlerCheck(
        "command.event",
        "subject, when present, must split into a title and a time",
        "no",
        "EventCommand.kt understands()",
    ),
    HandlerCheck(
        "context.vocabulary",
        "needs a type, flag or subject; the first matching phrase wins; the messages phrases join only "
        "when a type is a message word, and match as context.vocabulary",
        "yes",
        "VocabularyHandler.kt, VocabularyPhrases.kt",
    ),
    HandlerCheck(
        "summary.context",
        "as context.vocabulary, with summary.context.messages as its messages phrases",
        "yes",
        "SummarizeContextHandler.kt, VocabularyPhrases.kt",
    ),
)

_ARITHMETIC_SYMBOLS = "+-*/×÷^%()−"
_ARITHMETIC_WORDS = (
    "math.plus",
    "math.minus",
    "math.times",
    "math.divide",
    "math.power",
    "math.percent",
    "math.of",
    "math.root",
    "math.squared",
    "math.cubed",
)


def _is_digit(char: str) -> bool:
    return unicodedata.category(char) == "Nd"


def _is_letter(char: str) -> bool:
    return unicodedata.category(char).startswith("L")


_RECIPIENTS = frozenset({"compose.message", "compose.email", "compose.email.address"})


def _number_like(text: str) -> bool:
    """What Veya's contact commands leave to the number commands: a value starting with a digit or +."""
    return _is_digit(text[0]) or text[0] == "+"


_ADDRESS = javaregex.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")


def starts_with_address(text: str) -> bool:
    """`Addresses.starts` (EmailCommand.kt): the first word, without trailing punctuation, is an address."""
    end = text.find(" ")
    end = len(text) if end < 0 else end
    while end > 0 and not (_is_letter(text[end - 1]) or _is_digit(text[end - 1])):
        end -= 1
    at = text.find("@")
    if at <= 0 or at >= end:
        return False
    return _ADDRESS.fullmatch(text[:end]) is not None


class _Arithmetic:
    """`Arithmetic.mightBe`: false when text surely isn't arithmetic."""

    def __init__(self, lexicon: Lexicon):
        self.words = [
            w.lower()
            for name in _ARITHMETIC_WORDS
            for w in _table(lexicon, name, optional=True)
            if _utf16_length(w) >= 3
        ]

    def might_be(self, text: str) -> bool:
        if any(_is_digit(c) or c in _ARITHMETIC_SYMBOLS for c in text):
            return True
        lower = text.lower()
        return any(self._contains_word(lower, w) for w in self.words)

    @staticmethod
    def _contains_word(text: str, word: str) -> bool:
        start = text.find(word)
        while start >= 0:
            end = start + len(word)
            if (start == 0 or not _is_letter(text[start - 1])) and (
                end == len(text) or not _is_letter(text[end])
            ):
                return True
            start = text.find(word, start + 1)
        return False


def _table(lexicon: Lexicon, name: str, optional: bool = False) -> list[str]:
    """The words of list [name]: Veya keeps `[words]`, `[values]` and platform names in one table."""
    found = name in lexicon.words or name in lexicon.values or name in _PLATFORM_LISTS
    if not found:
        if optional:
            return []
        raise KeyError(f"Lexicon has no list {name}")
    out = list(lexicon.words.get(name, []))
    out += [w for w in lexicon.values.get(name, {}) if w not in out]
    out += [w for w in _PLATFORM_LISTS.get(name, "").split() if w not in out]
    return out


# ---------------------------------------------------------------------------------------------
# The matcher
# ---------------------------------------------------------------------------------------------


class Matcher:
    """Resolves text to an intent the way Veya does, phrase by phrase.

    [lists] supplies runtime lists (`types`, `flags`; `pages` and `scopes` are built from the lexicon
    unless given). Intents that use a runtime list that is not supplied are skipped, as in Veya, and
    recorded in [skipped]. [intents] limits and orders the intents (default: all, in Veya's order, without
    helpers). [fillers] False normalises without fillers or wake words, like a bare `IntentEngine`.
    [checks] False turns off the mirrored handler checks.
    """

    def __init__(
        self,
        lexicon: Lexicon,
        *,
        lists: Mapping[str, Collection[str]] | None = None,
        intents: Collection[str] | None = None,
        fillers: bool = True,
        checks: bool = True,
    ):
        self.lexicon = lexicon
        self.lists: dict[str, list[str]] = {k: list(v) for k, v in (lists or {}).items()}
        built = ((PAGES, _PAGE_WORDS, SETTINGS_PAGES), (SCOPES, _SCOPE_WORDS, SEARCH_SCOPES))
        for name, prefix, entries in built:
            if name not in self.lists:
                words = [_table(lexicon, prefix + entry, optional=True) for entry in entries]
                self.lists[name] = list(dict.fromkeys(w for group in words for w in group))
        self.normalize = Normalizer.of(lexicon) if fillers else NO_FILLERS
        self.checks = checks
        self._arithmetic = _Arithmetic(lexicon)
        self.skipped: dict[str, str] = {}
        self.phrases: dict[str, list[Phrase]] = {}
        for intent in self._ordered(intents):
            try:
                self.phrases[intent] = self.compile(intent)
            except _MissingList as missing:
                self.skipped[intent] = f"runtime list <{missing.name}> not supplied"
        message_type = any(
            w in self.lists.get("types", []) for w in _table(lexicon, _MESSAGE_WORDS, optional=True)
        )
        for messages in VOCABULARY_PHRASES.values():
            if messages in self.phrases and not message_type:
                del self.phrases[messages]
                self.skipped[messages] = "no type is a message word (vocabulary.message)"

    def _ordered(self, intents: Collection[str] | None) -> list[str]:
        sections = self.lexicon.intents
        known = [i for i in sections if i not in HELPERS]
        known += [h for h, section in SHARED_PHRASES.items() if section in sections]
        if intents is not None:
            unknown = set(intents) - set(known) - set(HELPERS)
            if unknown:
                raise KeyError(f"Not lexicon intents: {sorted(unknown)}")
            known = [i for i in [*sections, *SHARED_PHRASES] if i in set(intents)]
        rank = {intent: index for index, intent in enumerate(VEYA_ORDER)}
        return sorted(known, key=lambda i: (rank.get(i, len(rank)), i))

    @functools.cached_property
    def _units(self) -> Units:
        return Units(self.lexicon)

    @property
    def intents(self) -> list[str]:
        return list(self.phrases)

    def words(self, name: str) -> list[str]:
        if name in self.lists:
            return self.lists[name]
        if name in RUNTIME_LISTS:
            raise _MissingList(name)
        return _table(self.lexicon, name)

    def compile(self, intent: str) -> list[Phrase]:
        """The phrases of [intent] (helpers included), like `Lexicon.phrases(intent, lists)`."""
        out = []
        for index, phrase in enumerate(self.lexicon.phrases[SHARED_PHRASES.get(intent, intent)]):
            slots: list[str] = []
            inner: dict[str, str] = {}
            regex = expand(phrase.pattern, self.words, slots, inner)
            javaregex.compile(regex)  # fail early on syntax Java would reject or we can't mirror
            required = requirements(phrase.pattern, self.words)
            out.append(
                Phrase(
                    intent,
                    index,
                    f32(phrase.confidence),
                    phrase.pattern,
                    regex,
                    tuple(slots),
                    inner,
                    tuple(tuple(g) for g in required),
                )
            )
        return out

    # PatternMatcher.match
    def match(self, text: str, intent: str, *, normalized: bool = False) -> Match | None:
        """The best phrase match of [intent] for [text], before any handler check."""
        norm = text if normalized else self.normalize(text)
        first = intent in FIRST_PHRASE
        vocabulary = intent in _VOCABULARY_INTENTS
        best: Match | None = None
        for phrase in self.phrases[intent]:
            if not first and best is not None and best.confidence >= phrase.confidence:
                continue
            if not phrase.may_match(norm):
                continue
            found = phrase.compiled.fullmatch(norm)
            if found is None:
                continue
            slots: dict[str, str] = {}
            spans: dict[str, tuple[int, int]] = {}
            for name in phrase.slots:
                value = found.group(name)
                if value is None or not value.strip():
                    continue
                start = found.start(name) + len(value) - len(value.lstrip())
                slots[name] = value.strip()
                spans[name] = (start, start + len(value.strip()))
            if self.checks and intent in _RECIPIENTS and "to" in slots:
                # EmailCommand and DraftMessageCommand drop what ends a name without being part of it.
                value = slots["to"].rstrip()
                while value and not (_is_letter(value[-1]) or _is_digit(value[-1])):
                    value = value[:-1]
                if value:
                    slots["to"] = value
                    spans["to"] = (spans["to"][0], spans["to"][0] + len(value))
            if vocabulary and self.checks and not any(k in slots for k in ("type", "flag", "subject")):
                continue
            best = Match(intent, phrase.confidence, phrase.index, norm, slots, spans)
            if first:
                break
        return best

    def candidates(self, text: str, *, normalized: bool = False) -> list[Match]:
        """Every intent whose phrases match [text], in Veya's order, before thresholds and checks."""
        norm = text if normalized else self.normalize(text)
        if not norm:
            return []
        return [m for intent in self.phrases if (m := self.match(norm, intent, normalized=True))]

    def accepted(self, match: Match) -> bool:
        """Whether the mirrored handler checks keep [match]."""
        subject = match.slots.get("subject")
        to = match.slots.get("to")
        if match.intent in ("command.call.contact", "command.text.contact"):
            return subject is not None and not _number_like(subject)
        if match.intent == "compose.message":
            return to is None or not _number_like(to)
        if match.intent in ("compose.email", "compose.email.address"):
            # The address instance takes typed addresses and numbers (it answers how to text a number).
            address = match.intent == "compose.email.address"
            return address == (to is not None and (starts_with_address(to) or _number_like(to)))
        if match.intent == "math.convert":
            source, target = match.slots.get("source"), match.slots.get("target")
            return source is not None and target is not None and self._units.convertible(source, target)
        if match.intent == "math.calculate":
            return (
                subject is not None
                and self._arithmetic.might_be(match.text)
                and self._arithmetic.might_be(subject)
            )
        if match.intent in _VOCABULARY_INTENTS:
            return any(k in match.slots for k in ("type", "flag", "subject"))
        return True

    # IntentEngine.resolve
    def resolve(
        self,
        text: str,
        *,
        veto: Callable[[Match], bool] | Collection[str] | None = None,
        normalized: bool = False,
    ) -> Resolution:
        """What Veya does with [text]: one intent, an ambiguity, or nothing.

        [veto] rejects candidates as unmirrored handler checks would: a set of intent ids, or a
        function returning True for a match to reject.
        """
        if veto is not None and not callable(veto):
            vetoed = set(veto)
            veto = lambda m: m.intent in vetoed  # noqa: E731
        found = self.candidates(text, normalized=normalized)
        if self.checks:
            found = [m for m in found if self.accepted(m)]
            # One handler per pair: its own phrases come first, so they win over its messages phrases.
            matched = {m.intent for m in found}
            found = [m for m in found if not any(VOCABULARY_PHRASES.get(i) == m.intent for i in matched)]
        if veto is not None:
            found = [m for m in found if not veto(m)]
        threshold = f32(ACCEPT_THRESHOLD)
        found = sorted((m for m in found if m.confidence >= threshold), key=lambda m: -m.confidence)
        if not found:
            return NO_MATCH
        top = found[0].confidence
        margin = f32(AMBIGUITY_MARGIN)
        close = [m for m in found if f32(top - m.confidence) < margin]
        if len(close) > 1:
            return Resolution("ambiguous", tuple(close))
        return Resolution("matched", (found[0],))


class _MissingList(KeyError):
    def __init__(self, name: str):
        super().__init__(name)
        self.name = name


def english(root: Path | None = None, **options) -> Matcher:
    """A matcher over the committed English lexicon snapshot."""
    base = root or Path(__file__).resolve().parent.parent
    return Matcher(load(base / "data/lexicon/en.lex"), **options)
