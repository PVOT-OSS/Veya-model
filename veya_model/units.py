# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Whether Veya can convert an amount between two units, the check `ConvertHandler` makes.

A port of `Tokens.kt`, `WordTable.kt`, `Numbers.kt` and the unit-finding half of `Units.kt`: the
handler declines a `math.convert` phrase match when `Units.convert(source, target)` is null, i.e. when
the source is not "<amount> <unit>" (or a bare unit) and the target a unit of the same kind. Only that
yes/no answer is mirrored; the arithmetic itself is Veya's.
"""

from __future__ import annotations

from collections.abc import Mapping

from veya_model import javaregex
from veya_model.lexicon import Lexicon

_SPLIT = javaregex.compile(r"[\s,]+")
_DECIMAL = javaregex.compile(r"\d+(\.\d+)?")
_COMPACT = javaregex.compile(r"(\d+(?:\.\d+)?)([^\d\s.].*)")
_BIG_DECIMAL = javaregex.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")  # Java BigDecimal(String)
_KINDS = ("length", "mass", "volume", "area", "speed", "data", "time")
_THOUSAND = 1000.0


def tokens(text: str) -> list[str]:
    """`Tokens.of`: lowercase words split on whitespace and commas."""
    return [t for t in _SPLIT.split(text.lower().replace("’", "'").strip()) if t]


class WordTable:
    """`WordTable.kt`: single words by value, and multi-word entries matched longest first."""

    def __init__(self, entries: Mapping[str, float]):
        self.single = {k: v for k, v in entries.items() if " " not in k}
        self.by_first: dict[str, list[tuple[list[str], float]]] = {}
        for key, value in entries.items():
            words = key.split(" ")
            self.by_first.setdefault(words[0], []).append((words, value))
        for entries_ in self.by_first.values():
            entries_.sort(key=lambda e: -len(e[0]))

    def get(self, word: str | None) -> float | None:
        return None if word is None else self.single.get(word)

    def __contains__(self, word: str | None) -> bool:
        return word is not None and word in self.single

    def at(self, words: list[str], start: int) -> tuple[float, int] | None:
        if start >= len(words):
            return None
        for entry, value in self.by_first.get(words[start], []):
            if words[start : start + len(entry)] == entry:
                return value, len(entry)
        return None

    @classmethod
    def of(cls, lexicon: Lexicon, name: str) -> WordTable:
        entries = {w: 0.0 for w in lexicon.words.get(name, [])}
        for word, value in lexicon.values.get(name, {}).items():
            entries.setdefault(word, value)
        return cls(entries)


def _get(words: list[str], index: int) -> str | None:
    return words[index] if 0 <= index < len(words) else None


class Numbers:
    """`Numbers.read`: a number in digits or words at a position, and how many tokens it used."""

    def __init__(self, lexicon: Lexicon):
        if "number" not in lexicon.values and "number" not in lexicon.words:
            raise KeyError("Lexicon has no list number")
        self.words = WordTable.of(lexicon, "number")
        self.tens = WordTable.of(lexicon, "number.tens")
        self.scales = WordTable.of(lexicon, "number.scale")
        self.joiners = WordTable.of(lexicon, "number.and")

    def read(self, words: list[str], start: int) -> tuple[float, int] | None:
        first = self._small(words, start)
        if first is None:
            return None
        total = 0.0
        current = first[0]
        index = start + first[1]
        while True:
            scale = self.scales.get(_get(words, index))
            if scale is None:
                break
            current *= scale
            index += 1
            if scale >= _THOUSAND:
                total += current
                current = 0.0
            if _get(words, index) in self.scales:
                continue
            nxt = index
            if _get(words, nxt) in self.joiners:
                nxt += 1
            more = self._small(words, nxt)
            if more is not None and not (more[0] >= 1 and more[0] % 1.0 == 0.0):
                more = None
            if more is None or (words[nxt] not in self.tens and not self._whole(words[nxt], more)):
                break
            current += more[0]
            index = nxt + more[1]
        return total + current, index - start

    def _whole(self, token: str, read: tuple[float, int]) -> bool:
        return bool(_DECIMAL.fullmatch(token)) or (self.words.get(token) == read[0] and read[1] == 1)

    def _small(self, words: list[str], start: int) -> tuple[float, int] | None:
        if start >= len(words):
            return None
        first = words[start]
        if _DECIMAL.fullmatch(first):
            return float(first), 1
        hyphen = first.split("-")
        if len(hyphen) == 2:
            ten, unit = self.tens.get(hyphen[0]), self.words.get(hyphen[1])
            if ten is not None and unit is not None and _is_digit(unit):
                return ten + unit, 1
        ten = self.tens.get(first)
        if ten is not None:
            unit = self.words.get(_get(words, start + 1))
            return (ten + unit, 2) if unit is not None and _is_digit(unit) else (ten, 1)
        return self.words.at(words, start)


def _is_digit(value: float) -> bool:
    return 1 <= value <= 9 and value % 1.0 == 0.0


class Units:
    """`Units.convert(source, target) != null`, without computing the result."""

    def __init__(self, lexicon: Lexicon):
        self.numbers = Numbers(lexicon)
        self.tables = [(kind, WordTable.of(lexicon, f"unit.{kind}")) for kind in _KINDS]
        self.zero = WordTable.of(lexicon, "unit.temperature.zero")
        self.degree = WordTable.of(lexicon, "unit.temperature.degree")

    def convertible(self, source: str, target: str) -> bool:
        target_words = tokens(target)
        source_words = self._expand(tokens(source))
        if not target_words or not source_words:
            return False
        to = {kind for kind, end in self._units(target_words, 0) if end == len(target_words)}
        if not to:
            return False
        amount = self._amount(source_words)
        start = amount if amount is not None else 0
        return any(
            kind in to for kind, end in self._units(source_words, start) if end == len(source_words)
        )

    def _amount(self, words: list[str]) -> int | None:
        if _BIG_DECIMAL.fullmatch(words[0]):
            return 1
        read = self.numbers.read(words, 0)
        return None if read is None else read[1]

    def _units(self, words: list[str], start: int) -> list[tuple[str, int]]:
        if start >= len(words):
            return []
        found = [(kind, start + hit[1]) for kind, table in self.tables if (hit := table.at(words, start))]
        zero, degree = self.zero.at(words, start), self.degree.at(words, start)
        if zero is not None and degree is not None and zero[1] == degree[1]:
            found.append(("temperature", start + zero[1]))
        return found

    @staticmethod
    def _expand(words: list[str]) -> list[str]:
        out = []
        for word in words:
            compact = _COMPACT.fullmatch(word)
            out.extend([compact.group(1), compact.group(2)] if compact else [word])
        return out
