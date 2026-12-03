# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Word n-gram overlap between what training sees and every evaluation set.

Training sees train rows, the texts of train hard negatives and the examples on the cards of actions it is
trained with. For each evaluation set this reports, for each n:

- `exact`: rows whose whole text is in training (cleaning should make this 0);
- `overlap`: rows sharing at least one word n-gram with training;
- `covered`: rows whose every word n-gram is in training (the phrasing is all there, in pieces).

A row shorter than n words counts as one n-gram: itself, which overlaps when it occurs inside a training
text. Requests are short, so n = 4 says "shares a phrase" and n = 8 "shares most of a sentence".
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

DEFAULT_N = (4, 8)


def words(text: str) -> tuple[str, ...]:
    return tuple(text.split())


def grams(tokens: Sequence[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) <= n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


class Index:
    """Every word n-gram of the training texts, for n up to the largest asked (short rows need all)."""

    def __init__(self, texts: Iterable[str], largest: int = max(DEFAULT_N)):
        self.largest = largest
        self.texts: set[str] = set()
        self.grams: set[tuple[str, ...]] = set()
        for text in texts:
            self.texts.add(text)
            tokens = words(text)
            for n in range(1, largest + 1):
                for i in range(len(tokens) - n + 1):
                    self.grams.add(tuple(tokens[i : i + n]))

    def __contains__(self, gram: tuple[str, ...]) -> bool:
        return gram in self.grams


@dataclass(frozen=True)
class Overlap:
    rows: int
    exact: int
    overlap: dict[int, int]
    covered: dict[int, int]

    def to_json(self) -> dict:
        return {
            "rows": self.rows,
            "exact": self.exact,
            "overlap": {str(n): v for n, v in self.overlap.items()},
            "covered": {str(n): v for n, v in self.covered.items()},
        }


def measure(index: Index, texts: Iterable[str], ns: Sequence[int] = DEFAULT_N) -> Overlap:
    if max(ns) > index.largest:
        raise ValueError(f"Index holds n-grams up to {index.largest}")
    rows = exact = 0
    overlap = dict.fromkeys(ns, 0)
    covered = dict.fromkeys(ns, 0)
    for text in texts:
        rows += 1
        exact += text in index.texts
        tokens = words(text)
        for n in ns:
            found = [g in index for g in grams(tokens, n)]
            if any(found):
                overlap[n] += 1
            if found and all(found):
                covered[n] += 1
    return Overlap(rows, exact, overlap, covered)
