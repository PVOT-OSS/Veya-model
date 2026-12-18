# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Public intent datasets: download at a pinned revision, check, read, and map to Veya's actions.

Only sources marked `train` in `data/sources.toml` are read, from their official download, and every file
read must match the SHA-256 pinned there. Archives are cached in `data/cache/` (never committed) and read
in place; nothing in them is extracted or run.

Each source's labels map to Veya's actions in `data/mappings/<source>.toml` (reviewed by hand):

- `"<action>"`: trusted. Kept as that action unless Veya's phrase rules answer something else.
- `["<action>", …]`: kept only when Veya's phrase rules answer one of these, as that one.
- `"none"`: out of scope. Kept as `none` unless Veya's phrase rules answer an action.
- a label missing from the file counts as `"none"` and is reported as `<label> (unmapped, …)`.
- `[split.<label>]`: `"<action>" = '<regex>'` sends the label's rows whose normalised text the regex finds to
  that action instead (first match in file order), for labels that hold two of Veya's actions, such as
  CLINC150's `greeting` ("hello there", "how are you doing"), or that hold one inside out-of-scope requests, such
  as MASSIVE's `transport_query` (directions among train times). The label's own entry, an action or `"none"`, is
  the rest's.
- `[drop]`: `<label> = '<regex>'` drops the label's rows the regex finds before anything else, for rows that
  cannot be the label's action, such as CLINC150 `change_user_name` rows that name no name to save.

Dropping where the rules disagree keeps the data from contradicting what Veya does; keeping trusted rows
the rules miss is where the model learns phrasings the rules don't know.

    python3 -m veya_model.external fetch            # all pinned sources into data/cache/
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import tarfile
import tomllib
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from veya_model.dataset import NONE, TEST, TRAIN, VALIDATION, Row
from veya_model.matcher import Matcher

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data/cache"
SOURCES = ROOT / "data/sources.toml"
MAPPINGS = ROOT / "data/mappings"
EXTERNAL = ("massive", "clinc150", "snips")
SNIPS_VALIDATION_SHARE = 0.1


class SourceNotAllowed(PermissionError):
    pass


class IntegrityError(ValueError):
    pass


@dataclass(frozen=True)
class Pin:
    name: str
    licence: str
    revision: str
    download: str
    archive_sha256: str | None
    files: Mapping[str, str]  # archive member -> SHA-256

    @property
    def archive_name(self) -> str:
        return f"{self.name}-{self.revision}.tar.gz"


def sources(path: Path = SOURCES) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def require(name: str, manifest: Mapping, use: str = "train") -> Mapping:
    """[name]'s entry in the manifest, if it may be used for [use]; raises otherwise."""
    entry = manifest.get(name)
    if entry is None:
        raise SourceNotAllowed(f"{name} is not in data/sources.toml")
    if entry.get("use") != use:
        raise SourceNotAllowed(f"{name} is {entry.get('use')!r} in data/sources.toml, not {use!r}")
    return entry


def pin(name: str, manifest: Mapping) -> Pin:
    entry = require(name, manifest)
    if not entry.get("download") or not entry.get("files"):
        raise SourceNotAllowed(f"{name} has no pinned download in data/sources.toml")
    return Pin(
        name,
        entry["licence"],
        str(entry["revision"]),
        entry["download"],
        entry.get("archive_sha256"),
        dict(entry["files"]),
    )


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(p: Pin, cache: Path = CACHE) -> dict[str, bytes]:
    """The pinned files of [p]'s cached archive, each checked against its SHA-256."""
    archive = cache / p.archive_name
    if not archive.exists():
        raise FileNotFoundError(f"{archive} is missing: run python3 -m veya_model.external fetch")
    blob = archive.read_bytes()
    if p.archive_sha256 and _sha256(blob) != p.archive_sha256:
        raise IntegrityError(f"{archive}: SHA-256 differs from the pin")
    out: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for name, expected in p.files.items():
            try:
                member = tar.getmember(name)
            except KeyError as error:
                raise IntegrityError(f"{archive}: no {name}") from error
            handle = tar.extractfile(member) if member.isfile() else None
            if handle is None:
                raise IntegrityError(f"{archive}: {name} is not a regular file")
            data = handle.read()
            if _sha256(data) != expected:
                raise IntegrityError(f"{archive}: {name} differs from its pinned SHA-256")
            out[name] = data
    return out


def fetch(p: Pin, cache: Path = CACHE, opener: Callable = urllib.request.urlopen) -> Path:
    """Downloads [p] into [cache] unless a checked copy is there; the result always passes `read`."""
    archive = cache / p.archive_name
    if archive.exists():
        try:
            read(p, cache)
            return archive
        except IntegrityError:
            archive.unlink()
    cache.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix(".part")
    with opener(p.download) as response, partial.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    partial.replace(archive)
    try:
        read(p, cache)
    except IntegrityError:
        archive.unlink()
        raise
    return archive


# ---------------------------------------------------------------------------------------------
# Loaders: (text, label, split) in the source's order, with its own splits named ours
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Example:
    text: str
    label: str
    split: str


def massive(files: Mapping[str, bytes]) -> Iterator[Example]:
    """MASSIVE en-US: `utt`, `intent`, `partition` (train, dev, test)."""
    splits = {"train": TRAIN, "dev": VALIDATION, "test": TEST}
    (data,) = (v for k, v in files.items() if k.endswith("/en-US.jsonl"))
    for line in data.decode("utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            yield Example(record["utt"], record["intent"], splits[record["partition"]])


def clinc150(files: Mapping[str, bytes]) -> Iterator[Example]:
    """CLINC150 `data_full.json`: [text, label] pairs; out-of-scope ones are labelled `oos`."""
    splits = {"train": TRAIN, "val": VALIDATION, "test": TEST, "oos_train": TRAIN, "oos_val": VALIDATION, "oos_test": TEST}
    (data,) = (v for k, v in files.items() if k.endswith("/data_full.json"))
    table = json.loads(data.decode("utf-8"))
    for part in ("train", "oos_train", "val", "oos_val", "test", "oos_test"):
        for text, label in table[part]:
            yield Example(text, label, splits[part])


def _decode(data: bytes) -> str:
    """UTF-8, or Latin-1 for the one SNIPS file saved that way (train_PlayMusic_full.json)."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def snips(files: Mapping[str, bytes], seed: int) -> Iterator[Example]:
    """SNIPS 2017-06: `train_<Intent>_full.json` is train (a seeded tenth to validation),
    `validate_<Intent>.json` is test."""
    for name in sorted(files):
        intent = name.rsplit("/", 2)[-2]
        test = name.rsplit("/", 1)[-1].startswith("validate_")
        for query in json.loads(_decode(files[name]))[intent]:
            text = "".join(part["text"] for part in query["data"])
            if test:
                split = TEST
            else:
                draw = int(_sha256(f"{seed}/{text}".encode()), 16) % 1000
                split = VALIDATION if draw < SNIPS_VALIDATION_SHARE * 1000 else TRAIN
            yield Example(text, intent, split)


def load(name: str, files: Mapping[str, bytes], seed: int) -> Iterator[Example]:
    if name == "massive":
        return massive(files)
    if name == "clinc150":
        return clinc150(files)
    if name == "snips":
        return snips(files, seed)
    raise SourceNotAllowed(f"No loader for {name}")


# ---------------------------------------------------------------------------------------------
# Mapping to Veya's actions
# ---------------------------------------------------------------------------------------------

TRUSTED = "trusted"
AGREED = "agreed"
RESOLVED = "resolved"
OUT_OF_SCOPE = "none"
DROP_EMPTY = "dropped: empty after normalising"
DROP_DISAGREE = "dropped: Veya's rules answer another action"
DROP_ANSWERED = "dropped: out of scope, but Veya's rules answer it"
DROP_UNRESOLVED = "dropped: Veya's rules answer none of the listed actions"
DROP_RULE = "dropped: the mapping's drop rule"
UNMAPPED = "(unmapped, taken as none)"


@dataclass(frozen=True)
class Split:
    """A label whose rows go to [rest], except those a rule's regex finds, which go to that rule's action."""

    rest: str
    rules: tuple[tuple[re.Pattern, str], ...]

    def __call__(self, text: str) -> str:
        return next((action for pattern, action in self.rules if pattern.search(text)), self.rest)


@dataclass(frozen=True)
class Drop:
    """A label whose rows [pattern] finds are dropped; the others go to [then]."""

    pattern: re.Pattern
    then: str | tuple[str, ...] | Split


Target = str | tuple[str, ...] | Split | Drop


def mapping(name: str, actions: Sequence[str], root: Path = MAPPINGS) -> dict[str, Target]:
    """`data/mappings/<name>.toml`'s labels, each checked to name known actions."""
    document = tomllib.loads((root / f"{name}.toml").read_text(encoding="utf-8"))
    table, splits = document["labels"], document.get("split", {})
    known = set(actions) | {NONE}
    out: dict[str, Target] = {}
    for label, target in table.items():
        targets = (target,) if isinstance(target, str) else tuple(target)
        unknown = [t for t in targets if t not in known]
        if unknown or not targets or (len(targets) > 1 and NONE in targets):
            raise ValueError(f"{name}.toml: {label} maps to {targets}; unknown or mixed with none: {unknown}")
        out[label] = target if isinstance(target, str) else targets
    for label, rules in splits.items():
        rest = out.get(label)
        unknown = [a for a in rules if a not in known or a == NONE]
        if not isinstance(rest, str) or unknown:
            raise ValueError(f"{name}.toml: split.{label} needs the label mapped to one action or none, and actions: "
                             f"{unknown}")
        out[label] = Split(rest, tuple((re.compile(regex), action) for action, regex in rules.items()))
    for label, regex in document.get("drop", {}).items():
        if label not in out or out[label] == NONE:
            raise ValueError(f"{name}.toml: drop.{label} needs the label mapped to an action")
        out[label] = Drop(re.compile(regex), out[label])
    return out


def apply(
    name: str, examples: Iterator[Example], table: Mapping[str, Target], matcher: Matcher
) -> tuple[list[Row], Counter]:
    """Rows labelled with Veya's actions, and (label, outcome, what Veya's rules answered) counts."""
    rows: list[Row] = []
    report: Counter = Counter()
    for example in examples:
        label = example.label
        target = table.get(label)
        if target is None:
            label, target = f"{label} {UNMAPPED}", NONE
        text = matcher.normalize(example.text)
        if not text:
            report[(label, DROP_EMPTY, "")] += 1
            continue
        if isinstance(target, Drop):
            if target.pattern.search(text):
                report[(label, DROP_RULE, "")] += 1
                continue
            target = target.then
        if isinstance(target, Split):
            target = target(text)
        found = matcher.resolve(text, normalized=True)
        candidates = {m.intent for m in found.candidates}
        answer = "+".join(sorted(candidates)) if found.kind == "ambiguous" else (found.intent or NONE)
        if isinstance(target, tuple):
            action, outcome = (found.intent, RESOLVED) if found.intent in target else (None, DROP_UNRESOLVED)
        elif target == NONE:
            action, outcome = (NONE, OUT_OF_SCOPE) if found.kind == "none" else (None, DROP_ANSWERED)
        elif found.kind == "none":
            action, outcome = target, TRUSTED
        elif target in candidates:
            action, outcome = target, AGREED
        else:
            action, outcome = None, DROP_DISAGREE
        report[(label, outcome, answer)] += 1
        if action is not None:
            rows.append(Row(text, action, name, text, f"{name}:{label}", None, example.split))
    return rows, report


def outcomes(report: Counter, by: Sequence[int] = (1,)) -> Counter:
    """[report] summed over all but the key positions in [by] (0 label, 1 outcome, 2 the rules' answer)."""
    out: Counter = Counter()
    for key, n in report.items():
        out[tuple(key[i] for i in by) if len(by) > 1 else key[by[0]]] += n
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m veya_model.external", description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["fetch", "check"], help="download, or only check the cache")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("sources", nargs="*", default=list(EXTERNAL))
    args = parser.parse_intermixed_args(argv)
    manifest = sources()
    failed = False
    for name in args.sources:
        p = pin(name, manifest)
        try:
            if args.command == "fetch":
                fetch(p, args.cache)
            else:
                read(p, args.cache)
            print(f"{name} {p.revision}: ok ({len(p.files)} files checked)")
        except (OSError, IntegrityError) as error:
            failed = True
            print(f"{name} {p.revision}: {error}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
