#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Keeps data/lexicon/ in step with Veya.

    sync_lexicon.py               copy the lexicon at the commit pinned in veya.toml
    sync_lexicon.py --to <rev>    pin a new Veya commit (default HEAD of the local checkout) and copy it
    sync_lexicon.py --check       report whether the local Veya checkout's HEAD differs from the snapshot

The snapshot is committed, so this repository builds and tests without a Veya checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "veya.toml"
SNAPSHOT = ROOT / "data" / "lexicon"
GOLDEN = SNAPSHOT / "action-cards"
sys.path.insert(0, str(ROOT))

from veya_model.lexicon import parse  # noqa: E402


def _git(checkout: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, check=True).stdout


def _files_at(checkout: Path, commit: str, directory: str, suffix: str = ".lex") -> dict[str, bytes]:
    names = _git(checkout, "ls-tree", "--name-only", f"{commit}:{directory}").decode().split()
    return {n: _git(checkout, "show", f"{commit}:{directory}/{n}") for n in names if n.endswith(suffix)}


def _write_pin(commit: str, files: dict[str, bytes]) -> None:
    text = CONFIG.read_text(encoding="utf-8")
    text = re.sub(r'(?m)^commit = ".*"$', f'commit = "{commit}"', text)
    text = re.sub(r"(?ms)^\[files\].*", "", text).rstrip("\n") + "\n\n[files]\n"
    for name in sorted(files):
        text += f'"{name}" = "{hashlib.sha256(files[name]).hexdigest()}"\n'
    CONFIG.write_text(text, encoding="utf-8")


def _intents(files: dict[str, bytes]) -> set[str]:
    return {i for content in files.values() for i in parse(content.decode("utf-8")).intents}


def main() -> int:
    arguments = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    arguments.add_argument("--to", metavar="REV", help="pin this Veya revision (e.g. HEAD)")
    arguments.add_argument("--check", action="store_true", help="report drift from the local Veya HEAD")
    options = arguments.parse_args()

    config = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["veya"]
    checkout = (ROOT / config["local_checkout"]).resolve()
    directory = config["lexicon_dir"]

    if options.check:
        head = _git(checkout, "rev-parse", "HEAD").decode().strip()
        latest = _files_at(checkout, head, directory)
        current = {p.name: p.read_bytes() for p in SNAPSHOT.glob("*.lex")}
        if latest == current:
            print(f"In sync with Veya {head[:12]}.")
            return 0
        added = sorted(_intents(latest) - _intents(current))
        removed = sorted(_intents(current) - _intents(latest))
        print(f"Veya {head[:12]} differs from the snapshot of {config['commit'][:12]}.")
        print(f"  intents added:   {', '.join(added) or 'none'}")
        print(f"  intents removed: {', '.join(removed) or 'none'}")
        print("  run: tools/sync_lexicon.py --to HEAD")
        return 1

    commit = _git(checkout, "rev-parse", options.to).decode().strip() if options.to else config["commit"]
    files = _files_at(checkout, commit, directory)
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    for old in SNAPSHOT.glob("*.lex"):
        if old.name not in files:
            old.unlink()
    for name, content in files.items():
        (SNAPSHOT / name).write_bytes(content)
        print(f"{name}: {len(content)} bytes from {commit[:12]}")
    if "cards_dir" in config:  # Veya's golden action cards, which tests/test_cards.py reproduces
        golden = _files_at(checkout, commit, config["cards_dir"], ".txt")
        GOLDEN.mkdir(exist_ok=True)
        for old in GOLDEN.glob("*.txt"):
            if old.name not in golden:
                old.unlink()
        for name, content in golden.items():
            (GOLDEN / name).write_bytes(content)
            print(f"action-cards/{name}: {len(content)} bytes from {commit[:12]}")
    _write_pin(commit, files)
    return 0


if __name__ == "__main__":
    sys.exit(main())
