# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Words and phrases for relational distillation: inputs the teacher embeds so that the student's request space
keeps the teacher's neighbours for words and turns of phrase no training request contains (phase 2.3).

They carry no label. The teacher scores how close they are to each other and to a batch's requests; nothing
here is generated text. Sources, each listed in `data/sources.toml` with use `train`:

| Set | Source | Licence |
| --- | --- | --- |
| `words` | whole words of the teacher's tokenizer vocabulary (`teacher.words`) | MIT |
| `wordnet` | Open English WordNet 2025: lemmas (also multi-word, "so long", "film") and usage examples | CC-BY-4.0 + WordNet licence |
| `dialogue` | user turns of Taskmaster-1 (self and WOZ dialogs) and MultiWOZ 2.1, split into sentences | CC-BY-4.0, MIT |

Every phrase is normalised like a request (Veya's normaliser), kept between one and 12 words, ASCII, and
dropped when it equals any validation or test request (`exclude`), so no evaluated request is distilled.

    python3 -m veya_model.phrases      # counts per set and a sample
"""

from __future__ import annotations

import gzip
import json
import random
import re
import sys
import tomllib
import zipfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data/cache/phrases"
SOURCES = ROOT / "data/sources.toml"
SETS = ("words", "wordnet", "dialogue")
MAX_WORDS = 12
SENTENCE = re.compile(r"(?<=[.!?])\s+")


class IntegrityError(RuntimeError):
    pass


def _checked(source: str, name: str) -> Path:
    """The cached file [name] of [source], downloaded once and checked against its SHA-256 in sources.toml."""
    import hashlib
    import urllib.request

    entry = tomllib.loads(SOURCES.read_text(encoding="utf-8"))[source]
    if entry["use"] != "train":
        raise IntegrityError(f"{source} is not a training source")
    digest = entry["files"][name]
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(entry["download"].format(revision=entry["revision"], file=name), path)  # noqa: S310
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise IntegrityError(f"{path}: SHA-256 differs from data/sources.toml")
    return path


def wordnet(lemmas: bool = True, examples: bool = True) -> Iterator[str]:
    """Lemmas (underscores as spaces) and usage examples of Open English WordNet."""
    path = _checked("open-english-wordnet", "english-wordnet-2025.xml.gz")
    lemma = re.compile(r'<Lemma writtenForm="([^"]+)"')
    example = re.compile(r"<Example[^>]*>([^<]+)</Example>")
    import html

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            for m in lemma.finditer(line) if lemmas else ():
                yield html.unescape(m.group(1)).replace("_", " ")
            for m in example.finditer(line) if examples else ():
                yield html.unescape(m.group(1)).strip('"')


def dialogue() -> Iterator[str]:
    """User turns of Taskmaster-1 and MultiWOZ 2.1, one sentence at a time."""
    for name in ("self-dialogs.json", "woz-dialogs.json"):
        for conversation in json.loads(_checked("taskmaster", name).read_text(encoding="utf-8")):
            for turn in conversation["utterances"]:
                if turn["speaker"] == "USER":
                    yield from SENTENCE.split(turn["text"])
    with zipfile.ZipFile(_checked("multiwoz", "MultiWOZ_2.1.zip")) as z:
        dialogues = json.loads(z.read("MultiWOZ_2.1/data.json"))
    for d in dialogues.values():
        for i, turn in enumerate(d["log"]):
            if i % 2 == 0:  # user turns; odd ones are the system's
                yield from SENTENCE.split(turn["text"])


def clean(texts: Iterable[str], normalize: Callable[[str], str], exclude: set[str]) -> list[str]:
    out = []
    for t in texts:
        if not t.isascii():
            continue
        t = normalize(t)
        words = t.split()
        if 1 <= len(words) <= MAX_WORDS and t not in exclude and any(c.isalpha() for c in t):
            out.append(t)
    return sorted(set(out))


def build(sets: Iterable[str], exclude: set[str], teacher: str = "multilingual-e5-small", cap: int = 0,
          seed: int = 1) -> list[str]:
    """The phrases of [sets], cleaned, without [exclude], at most [cap] per set (a seeded sample; 0: all)."""
    from veya_model.matcher import english

    normalize = english().normalize
    out: set[str] = set()
    for name in sets:
        if name == "words":
            from veya_model.teacher import words

            items = clean(words(teacher), normalize, exclude)
        elif name == "wordnet":
            items = clean(wordnet(), normalize, exclude)
        elif name == "dialogue":
            items = clean(dialogue(), normalize, exclude)
        else:
            raise ValueError(f"unknown phrase set {name!r} (known: {', '.join(SETS)})")
        if cap and len(items) > cap:
            items = sorted(random.Random(f"{seed}/{name}").sample(items, cap))
        out.update(items)
    return sorted(out)


def evaluated(splits) -> set[str]:
    """Every request a run is measured on (validation, test, held-out actions)."""
    return {r["text"] for split in ("validation", "test", "test_unseen") for r in splits.get(split, ())}


def main(argv: list[str] | None = None) -> int:
    """Counts per set, a sample, and each evaluation split's word n-gram overlap with the phrases (as in the
    data card's contamination table: `exact` whole requests, `overlap n` rows sharing an n-gram)."""
    from veya_model import contamination
    from veya_model.pairs import Data

    splits = Data.load().splits
    exclude = evaluated(splits)
    for name in SETS:
        items = build([name], exclude)
        print(name, len(items), random.Random(0).sample(items, min(8, len(items))))
        index = contamination.Index(items)
        for split in ("test", "test_unseen"):
            o = contamination.measure(index, (r["text"] for r in splits[split]))
            print(f"  {split}: rows {o.rows}, exact {o.exact}, "
                  + ", ".join(f"overlap {n} {100 * o.overlap[n] / o.rows:.1f} %" for n in o.overlap))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
