# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Request–action pairs and their splits.

A `Row` is one request (normalised like Veya's `Utterance`) with the action it should get: an intent id
or `none`. Rows from Veya's lexicon also carry slot spans and their *template*: the sentence with each
slot value replaced by `{slot}` ("set a timer for {subject}"). Splitting is by template, per action, so a
phrasing in validation or test never appears in train with other values.

Some actions are held out entirely: their rows (from every source) go only to `test_unseen`, and the
model meets them only as action cards there. That measures what a new SDK action gets on day one.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, replace

from veya_model.expand import NEEDS_SLOT, Expander

TRAIN = "train"
VALIDATION = "validation"
TEST = "test"
TEST_UNSEEN = "test_unseen"
SPLITS = (TRAIN, VALIDATION, TEST, TEST_UNSEEN)
EVAL_SPLITS = SPLITS[1:]

VEYA = "veya-lexicon"
NONE = "none"

# Actions kept out of training: each has a close sibling that stays in (photo/video, date.which/until,
# greeting/goodbye, compose.message/reply), so the test asks for the fine distinction zero-shot.
DEFAULT_HELD_OUT = ("command.video", "date.until", "talk.goodbye", "compose.reply")
VALIDATION_SHARE = 0.10
TEST_SHARE = 0.15


@dataclass(frozen=True)
class Row:
    text: str
    action: str
    source: str
    template: str  # the phrasing without slot values; for external rows, the text itself
    origin: str  # where it came from: "<intent>#<phrase>" for the lexicon, the source's own label otherwise
    slots: tuple[tuple[str, int, int, str], ...] | None = None  # None: not labelled (external rows)
    split: str | None = None  # the source's own split for external rows, ours once assigned

    def to_json(self) -> dict:
        return {
            "text": self.text,
            "action": self.action,
            "slots": None
            if self.slots is None
            else [{"name": n, "start": s, "end": e, "value": v} for n, s, e, v in self.slots],
            "source": self.source,
            "origin": self.origin,
            "template": self.template,
        }


def template(text: str, slots: Iterable[tuple[str, int, int, str]]) -> str:
    """[text] with every slot span replaced by `{name}`."""
    out = text
    for name, start, end, _ in sorted(slots, key=lambda s: -s[1]):
        out = out[:start] + "{" + name + "}" + out[end:]
    return out


def veya_rows(gen: Expander, per_phrase: int) -> Iterator[Row]:
    """Labelled sentences for every phrase of every intent, in Veya's order."""
    for intent in gen.matcher.intents:
        for phrase in gen.matcher.phrases[intent]:
            if intent in NEEDS_SLOT and NEEDS_SLOT[intent] not in phrase.slots:
                continue
            for sentence in gen.phrase(phrase, gen.count(intent, per_phrase)):
                yield Row(
                    sentence.text,
                    sentence.intent,
                    VEYA,
                    template(sentence.text, sentence.slots),
                    f"{intent}#{phrase.index}",
                    sentence.slots,
                )


def split_veya(
    rows: Iterable[Row], held_out: Collection[str], seed: int, train_templates: Collection[tuple[str, str]] = ()
) -> list[Row]:
    """Rows of the lexicon assigned to splits by template.

    Per action, templates are shuffled with [seed]; about 15% go to test and 10% to validation (at least
    one each when the action has three templates to spare), the rest to train. [train_templates]
    (action, template) are always train: the phrasings shown on action cards. Held-out actions go wholly
    to test_unseen.
    """
    groups: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row.action][row.template].append(row)
    forced = set(train_templates)
    out: list[Row] = []
    for action in sorted(groups):
        by_template = groups[action]
        if action in held_out:
            out += [replace(r, split=TEST_UNSEEN) for t in sorted(by_template) for r in by_template[t]]
            continue
        pinned = sorted(t for t in by_template if (action, t) in forced)
        free = sorted(t for t in by_template if (action, t) not in forced)
        random.Random(f"{seed}/{action}").shuffle(free)
        total = len(by_template)
        n_test = round(total * TEST_SHARE)
        n_val = round(total * VALIDATION_SHARE)
        if len(free) >= 3:
            n_test, n_val = max(1, n_test), max(1, n_val)
        spare = len(free) - (0 if pinned else 1)  # train keeps at least one template
        n_test = max(0, min(n_test, spare))
        n_val = max(0, min(n_val, spare - n_test))
        assigned = {t: TEST for t in free[:n_test]}
        assigned.update({t: VALIDATION for t in free[n_test : n_test + n_val]})
        for t in sorted(by_template):
            out += [replace(r, split=assigned.get(t, TRAIN)) for r in by_template[t]]
    return out


def split_external(rows: Iterable[Row], held_out: Collection[str]) -> list[Row]:
    """External rows keep their source's split, except rows of held-out actions, which go to test_unseen."""
    return [replace(r, split=TEST_UNSEEN if r.action in held_out else r.split) for r in rows]


@dataclass
class Cleaning:
    conflicts: Counter  # (source, split) of rows whose text has two different actions
    duplicates: Counter  # (source, split) of a text already in the same or an earlier split
    card_examples: Counter  # (source, split) of eval rows that are a card's example

    def total(self) -> int:
        return sum(self.conflicts.values()) + sum(self.duplicates.values()) + sum(self.card_examples.values())


def clean(rows: Iterable[Row], card_examples: Collection[str] = ()) -> tuple[list[Row], Cleaning]:
    """Rows without label conflicts and without repeats across splits.

    A text labelled with two actions anywhere is dropped everywhere. A text is kept once, in the first
    split of train, validation, test, test_unseen it appears in. Evaluation rows that are some card's
    example are dropped: the card gives them away.
    """
    rows = list(rows)
    actions: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        actions[row.text].add(row.action)
    report = Cleaning(Counter(), Counter(), Counter())
    order = {name: index for index, name in enumerate(SPLITS)}
    seen: set[str] = set()
    examples = set(card_examples)
    kept: list[Row] = []
    for row in sorted(rows, key=lambda r: order[r.split]):  # stable: keeps the order within a split
        key = (row.source, row.split)
        if len(actions[row.text]) > 1:
            report.conflicts[key] += 1
        elif row.text in seen:
            report.duplicates[key] += 1
        elif row.split != TRAIN and row.text in examples:
            report.card_examples[key] += 1
        else:
            seen.add(row.text)
            kept.append(row)
    return kept, report


def counts(rows: Iterable[Row]) -> Mapping[str, Counter]:
    """Rows per action, per split."""
    out: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        out[row.split][row.action] += 1
    return out
