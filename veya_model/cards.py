# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Action cards: the text the action encoder reads, one per built-in action (docs/contract.md).

    action: command.timer
    says: Set a timer
    slots: subject (a duration)
    examples: set timer | set timer 10 minutes | set 10 minutes timer

- `says` is the display name Veya gives the handler (`IntentDescriptor.displayName`, English strings at
  the commit in `veya.toml`); `SAYS` cites each one.
- `slots` lists the action's slots in order of first appearance in its phrases, each with its kind
  (`SLOT_KINDS`).
- `examples` are canonical renderings of the action's phrases, made without randomness (`render`), each
  checked by the matcher to resolve to the action with the slot values it was given. Round by round, every
  phrase gives its next variant, until `MAX_EXAMPLES` are found; the card is then cut, last example first,
  to `MAX_PIECES` word-and-punctuation pieces (the tokenizer does not exist yet; 96 pieces leave room under
  the contract's 128 tokens).

The same lexicon, values and rules always give byte-identical cards.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from re import _constants as sre
from re import _parser as sre_parse

from veya_model import javaregex
from veya_model.expand import _LETTERS, _PREFERRED, NEEDS_SLOT, SlotValues, _accepts, _Impossible
from veya_model.matcher import ANY, Matcher, Phrase

NONE = "none"
MAX_EXAMPLES = 6
MAX_VARIANTS = 6
MAX_PIECES = 96
_PIECE = re.compile(r"\w+|[^\w\s]")

# Veya's display name for each handler (English `res/values/strings.xml` at the pinned commit), as
# `(string, resource)`. Sections that are another handler's phrases take that handler's name.
SAYS: Mapping[str, tuple[str, str]] = {
    "device.battery": ("Battery level", "platform/android intent_battery"),
    "device.torch.on": ("Turn on the flashlight", "platform/android intent_torch_on"),
    "device.torch.off": ("Turn off the flashlight", "platform/android intent_torch_off"),
    "app.open": ("Open an app", "platform/android intent_open_app"),
    "device.find": ("Find a lost phone", "platform/android intent_find_device"),
    "settings.open": ("Open settings", "platform/android intent_open_settings"),
    "time.now": ("Current time", "platform/android intent_time"),
    "date.today": ("Today's date", "platform/android intent_date"),
    "device.info": ("Device information", "platform/android intent_device_info"),
    "math.calculate": ("Calculate", "platform/android intent_calculate"),
    "math.convert": ("Convert units", "platform/android intent_convert"),
    "date.until": ("Days until a date", "platform/android intent_date_until"),
    "date.which": ("Find a date", "platform/android intent_date_which"),
    "calendar.next": ("Your next event", "platform/android intent_calendar_next"),
    "calendar.day": ("Your calendar for a day", "platform/android intent_calendar_day"),
    "talk.greeting": ("Say hello", "platform/android intent_talk_greeting"),
    "talk.thanks": ("Say thanks", "platform/android intent_talk_thanks"),
    "talk.identity": ("Who Veya is", "platform/android intent_talk_identity"),
    "talk.help": ("What Veya can do", "platform/android intent_talk_help"),
    "talk.wellbeing": ("How Veya is", "platform/android intent_talk_wellbeing"),
    "talk.goodbye": ("Say goodbye", "platform/android intent_talk_goodbye"),
    "command.timer": ("Set a timer", "capabilities command_timer"),
    "command.alarm": ("Set an alarm", "capabilities command_alarm"),
    "command.alarms": ("Show alarms", "capabilities command_alarms"),
    "command.map": ("Show a place", "capabilities command_map"),
    "command.web": ("Search the web", "capabilities command_web"),
    "command.play": ("Play something", "capabilities command_play"),
    "command.link": ("Open a link", "capabilities command_link"),
    "command.event": ("Add a calendar event", "capabilities command_event"),
    "command.call": ("Call a number", "capabilities command_call"),
    "command.text": ("Text a number", "capabilities command_text"),
    "command.photo": ("Take a photo", "capabilities command_photo"),
    "command.video": ("Record a video", "capabilities command_video"),
    "command.audio": ("Record audio", "capabilities command_audio"),
    "command.call.contact": ("Call a contact", "capabilities command_call_contact"),
    "command.text.contact": ("Text a contact", "capabilities command_text_contact"),
    "compose.message": ("Draft a text", "capabilities command_draft_message"),
    "compose.email": ("Write an email", "capabilities command_email"),
    "compose.email.address": ("Write an email", "capabilities command_email"),
    "context.vocabulary": ("Look up something in your apps", "platform/binder intent_app_data"),
    "context.vocabulary.messages": ("Look up something in your apps", "platform/binder intent_app_data"),
    "summary.text": ("Summarize text", "platform/binder intent_summarize_text"),
    "summary.context": ("Summarize what your apps share", "platform/binder intent_summarize_context"),
    "summary.context.messages": ("Summarize what your apps share", "platform/binder intent_summarize_context"),
    "search.phone": ("Search the phone", "capabilities intent_search_phone"),
    "compose.reply": ("Suggest replies", "platform/binder intent_quick_reply"),
}
# The `none` card: what wins when no action fits. It has no slots and no examples.
NONE_SAYS = "Nothing Veya can do"

# What each slot holds, per action. Kinds are short noun phrases; the same kind means the same thing
# everywhere, so a request's slot can be matched to a card's slot by kind.
_APP = "an app"
_CONTACT = "a contact name"
_DATE = "a date"
_DAY = "a day"
_DESCRIPTION = "a description"
_FLAG = "an item flag"
_NUMBER = "a phone number"
_TEXT = "message text"
_TOPIC = "a topic"
_TYPE = "an item type"
SLOT_KINDS: Mapping[str, Mapping[str, str]] = {
    "app.open": {"app": _APP},
    "settings.open": {"page": "a settings page"},
    "math.calculate": {"subject": "an arithmetic expression"},
    "math.convert": {"source": "an amount with a unit", "target": "a unit"},
    "date.until": {"subject": _DATE},
    "date.which": {"subject": _DATE},
    "calendar.day": {"subject": _DAY},
    "command.timer": {"subject": "a duration"},
    "command.alarm": {"subject": "a time"},
    "command.alarms": {"subject": _DAY},
    "command.map": {"subject": "a place"},
    "command.web": {"subject": "a web search"},
    "command.play": {"subject": "music or media"},
    "command.link": {"subject": "a web address"},
    "command.event": {"subject": "an event and its time"},
    "command.call": {"subject": _NUMBER},
    "command.text": {"number": _NUMBER, "subject": _TEXT},
    "command.photo": {"subject": _DESCRIPTION},
    "command.video": {"subject": _DESCRIPTION},
    "command.audio": {"subject": _DESCRIPTION},
    "command.call.contact": {"subject": _CONTACT},
    "command.text.contact": {"subject": "a contact name and message text"},
    "compose.message": {"to": _CONTACT, "body": _TEXT},
    "compose.email": {"to": _CONTACT, "about": _TOPIC, "body": _TEXT},
    "compose.email.address": {"to": "an email address", "about": _TOPIC, "body": _TEXT},
    "context.vocabulary": {"flag": _FLAG, "type": _TYPE, "subject": "a name or topic", "app": _APP},
    "context.vocabulary.messages": {"subject": _CONTACT, "flag": _FLAG},
    "summary.text": {"text": "pasted text"},
    "summary.context": {"flag": _FLAG, "type": _TYPE, "subject": "a name or topic", "app": _APP},
    "summary.context.messages": {"flag": _FLAG, "subject": _CONTACT},
    "search.phone": {"query": "what to find", "app": "a place on the phone"},
    "compose.reply": {"to": _CONTACT, "body": _TEXT},
}


@dataclass(frozen=True)
class Card:
    action: str
    says: str
    slots: tuple[tuple[str, str], ...]  # name, kind
    examples: tuple[str, ...]

    @property
    def text(self) -> str:
        return format_card(self.action, self.says, self.slots, self.examples)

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


def format_card(action: str, says: str, slots: Sequence[tuple[str, str]], examples: Sequence[str]) -> str:
    """The contract's card text. Empty lists leave nothing after the colon."""
    for field_value in (action, says, *(n for n, _ in slots), *(k for _, k in slots), *examples):
        if "\n" in field_value or not field_value.strip():
            raise ValueError(f"Card fields are single non-empty lines: {field_value!r}")
    for example in examples:
        if "|" in example:
            raise ValueError(f"An example may not contain '|': {example!r}")
    lines = (
        f"action: {action}",
        f"says: {says}",
        "slots:" + ("" if not slots else " " + ", ".join(f"{n} ({k})" for n, k in slots)),
        "examples:" + ("" if not examples else " " + " | ".join(examples)),
    )
    return "\n".join(lines)


def pieces(text: str) -> int:
    """Word-and-punctuation pieces: the token budget's stand-in until the tokenizer exists."""
    return len(_PIECE.findall(text))


class _Canonical:
    """One string a parsed pattern accepts, the same every time for the same [variant].

    Alternations take branch `variant mod n` (the next one that can produce text); optional parts are
    taken when they hold a slot or the variant is odd; other repeats run their minimum; character classes
    give their first preferred character.
    """

    def __init__(self, variant: int, slots: Mapping[int, str], fill: Callable[[str, list, _Canonical], str]):
        self.variant = variant
        self.slots = slots
        self.fill = fill

    def walk(self, items) -> str:
        return "".join(self.node(op, av) for op, av in items)

    def holds_slot(self, items) -> bool:
        for op, av in items:
            if op is sre.SUBPATTERN and (av[0] in self.slots or self.holds_slot(av[3])):
                return True
            if op is sre.BRANCH and any(self.holds_slot(option) for option in av[1]):
                return True
            if op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT) and self.holds_slot(av[2]):
                return True
            if op is sre.ATOMIC_GROUP and self.holds_slot(av):
                return True
        return False

    def node(self, op, av) -> str:
        if op is sre.LITERAL:
            return chr(av)
        if op is sre.NOT_LITERAL:
            return next(c for c in _LETTERS if ord(c) != av)
        if op is sre.ANY:
            return _LETTERS[0]
        if op is sre.IN:
            accepted = [c for c in _PREFERRED if _accepts(av, c)]
            if not accepted:
                raise _Impossible
            return accepted[0]
        if op is sre.AT:
            return ""
        if op is sre.BRANCH:
            options = list(av[1])
            for k in range(len(options)):
                try:
                    return self.walk(options[(self.variant + k) % len(options)])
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
            count = low
            if count == 0 and high is not sre.MAXREPEAT and high >= 1:
                count = 1 if (self.variant % 2 == 1 or self.holds_slot(inner)) else 0
            return "".join(self.walk(inner) for _ in range(count))
        if op is sre.ASSERT_NOT and not av[1]:
            raise _Impossible
        if op in (sre.ASSERT, sre.ASSERT_NOT):
            return ""
        raise javaregex.UnsupportedRegex(f"Cannot render {op}")


def render(matcher: Matcher, phrase: Phrase, variant: int, values: SlotValues) -> tuple[str, dict[str, str]] | None:
    """Variant [variant] of [phrase] as normalised text with its slot values, or None if Veya wouldn't
    resolve it to [phrase]'s intent with exactly those values."""
    parsed = sre_parse.parse(javaregex.translate(phrase.regex), sre_parse.SRE_FLAG_ASCII)
    slots = {gid: name for name, gid in parsed.state.groupdict.items()}
    table = {**values.DEFAULT, **values.BY_INTENT.get(phrase.intent, {})}
    joint = values.JOINT.get(phrase.intent)
    if joint:
        table.update({k: (v,) for k, v in joint[variant % len(joint)].items()})
    expected: dict[str, str] = {}

    def fill(name: str, inner, walker: _Canonical) -> str:
        pattern = javaregex.compile(phrase.slot_regex[name])
        fitting = [v for v in table.get(name, ()) if pattern.fullmatch(v)]
        if fitting:
            value = fitting[variant % len(fitting)]
        elif phrase.slot_regex[name] == ANY:
            raise _Impossible  # free text with no value to put in it
        else:
            value = walker.walk(inner)
        if value.strip():
            expected[name] = value.strip()
        return value

    try:
        raw = _Canonical(variant, slots, fill).walk(parsed)
    except _Impossible:
        return None
    text = matcher.normalize(raw)
    if not text or matcher.normalize(text) != text:
        return None
    found = matcher.resolve(text)
    if found.intent != phrase.intent or dict(found.match.slots) != expected:
        return None
    return text, expected


def examples(matcher: Matcher, intent: str, values: SlotValues) -> list[str]:
    phrases = [p for p in matcher.phrases[intent] if intent not in NEEDS_SLOT or NEEDS_SLOT[intent] in p.slots]
    out: list[str] = []
    for variant in range(MAX_VARIANTS):
        for phrase in phrases:
            rendered = render(matcher, phrase, variant, values)
            if rendered and rendered[0] not in out:
                out.append(rendered[0])
                if len(out) == MAX_EXAMPLES:
                    return out
    return out


def slots_of(matcher: Matcher, intent: str) -> tuple[tuple[str, str], ...]:
    names: list[str] = []
    for phrase in matcher.phrases[intent]:
        if intent in NEEDS_SLOT and NEEDS_SLOT[intent] not in phrase.slots:
            continue
        names += [s for s in phrase.slots if s not in names]
    kinds = SLOT_KINDS.get(intent, {})
    missing = [n for n in names if n not in kinds]
    if missing:
        raise KeyError(f"{intent}: no kind for slots {missing} (add them to SLOT_KINDS)")
    return tuple((n, kinds[n]) for n in names)


def card(matcher: Matcher, intent: str, values: SlotValues) -> Card:
    if intent not in SAYS:
        raise KeyError(f"{intent}: no display name (add Veya's to SAYS)")
    built = Card(intent, SAYS[intent][0], slots_of(matcher, intent), tuple(examples(matcher, intent, values)))
    while len(built.examples) > 1 and pieces(built.text) > MAX_PIECES:
        built = Card(built.action, built.says, built.slots, built.examples[:-1])
    return built


def none_card() -> Card:
    return Card(NONE, NONE_SAYS, (), ())


def cards(matcher: Matcher, values: SlotValues | None = None) -> list[Card]:
    """A card for every intent of [matcher], in its order, then the `none` card."""
    values = values or SlotValues()
    return [card(matcher, intent, values) for intent in matcher.intents] + [none_card()]
