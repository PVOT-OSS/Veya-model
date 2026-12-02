#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Copies Veya's lexicon files at the commit pinned in veya.toml into data/lexicon/ (not committed)."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    config = tomllib.loads((ROOT / "veya.toml").read_text(encoding="utf-8"))["veya"]
    checkout = (ROOT / config["local_checkout"]).resolve()
    commit, directory = config["commit"], config["lexicon_dir"]
    listing = subprocess.run(
        ["git", "-C", str(checkout), "ls-tree", "--name-only", f"{commit}:{directory}"],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    target = ROOT / "data" / "lexicon"
    target.mkdir(parents=True, exist_ok=True)
    for name in (n for n in listing if n.endswith(".lex")):
        content = subprocess.run(
            ["git", "-C", str(checkout), "show", f"{commit}:{directory}/{name}"],
            capture_output=True, check=True,
        ).stdout
        (target / name).write_bytes(content)
        print(f"{name}: {len(content)} bytes from {commit[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
