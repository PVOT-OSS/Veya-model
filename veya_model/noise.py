# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Typed noise on a request: short forms ("pls", "lvl", from data/mappings/noise.toml), dropped vowels, a missing,
doubled or swapped letter. "batry lvl pls" is still a battery question, not a request for the writer: noisy
copies of Veya's training requests keep their action and train needs_writer = 0, and the evaluation scores a
noisy copy of the test requests (another seed) for both. Standard library only."""

from __future__ import annotations

import random
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHORT = ROOT / "data/mappings/noise.toml"
VOWELS = set("aeiou")


def short_forms(path: Path = SHORT) -> dict[str, list[str]]:
    return {k: list(v) for k, v in tomllib.loads(path.read_text(encoding="utf-8"))["short"].items()}


def fillers(path: Path = SHORT) -> list[str]:
    return list(tomllib.loads(path.read_text(encoding="utf-8"))["filler"]["words"])


class Noise:
    """With [filler] words, one more kind of edit drops one of them into the request ("pls timer 10 min")."""

    def __init__(self, short: dict[str, list[str]] | None = None, filler: list[str] | None = None):
        self.short = short_forms() if short is None else short
        self.filler = filler or []

    def __call__(self, text: str, rng: random.Random, edits: int = 2) -> str:
        """[text] with 1–[edits] edits; the same text when none applies."""
        words = text.split(" ")
        for _ in range(rng.randint(1, edits)):
            ops = [self._shorten, self._no_vowels, self._typo] + ([self._fill] if self.filler else [])
            rng.shuffle(ops)
            for op in ops:
                if op(words, rng):
                    break
        return " ".join(w for w in words if w)

    def _fill(self, words: list[str], rng: random.Random) -> bool:
        if any(w in self.filler for w in words):
            return False
        words.insert(rng.randint(0, len(words)), rng.choice(self.filler))
        return True

    def _shorten(self, words: list[str], rng: random.Random) -> bool:
        options = [i for i, w in enumerate(words) if w in self.short]
        if not options:
            return False
        i = rng.choice(options)
        words[i] = rng.choice(self.short[words[i]])
        return True

    @staticmethod
    def _no_vowels(words: list[str], rng: random.Random) -> bool:
        options = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha() and sum(c in VOWELS for c in w[1:]) >= 2]
        if not options:
            return False
        i = rng.choice(options)
        words[i] = words[i][0] + "".join(c for c in words[i][1:] if c not in VOWELS)
        return True

    @staticmethod
    def _typo(words: list[str], rng: random.Random) -> bool:
        options = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha()]
        if not options:
            return False
        i = rng.choice(options)
        w = words[i]
        k = rng.randrange(1, len(w) - 1)
        kind = rng.choice(("drop", "double", "swap"))
        if kind == "drop":
            words[i] = w[:k] + w[k + 1 :]
        elif kind == "double":
            words[i] = w[: k + 1] + w[k:]
        else:
            words[i] = w[:k] + w[k + 1] + w[k] + w[k + 2 :]
        return True
