# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Search by meaning: how well a model ranks the items of `data/checks/search.toml` for each query. A query is a
request (request encoder), an item is read like a card (action encoder), and the score is their dot product, as
Veya scores cards.

    .venv/bin/python -m veya_model.search runs/p21                          # a trained model
    .venv/bin/python -m veya_model.search --teacher multilingual-e5-small   # the teacher, query: and passage:
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEARCH_CHECKS = ROOT / "data/checks/search.toml"
TOP = 3
PRECISION = 0.8  # of the pairs at or above the fitted threshold, at least this share are wanted


@dataclass(frozen=True)
class Checks:
    items: dict[str, str]
    queries: tuple[tuple[str, frozenset[str]], ...]


def load(path: Path = SEARCH_CHECKS) -> Checks:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    items = dict(raw["items"])
    queries = tuple((q["text"], frozenset(q["items"])) for q in raw["query"])
    for text, wanted in queries:
        if not wanted or not wanted <= items.keys():
            raise ValueError(f"{path}: {text!r} names items that are not listed")
    return Checks(items, queries)


def score(similarity: Sequence[Sequence[float]], checks: Checks) -> dict:
    """[similarity] has a row per query and a column per item, in the order of [checks]. A query counts as found
    at the rank of its best-ranked wanted item."""
    keys = list(checks.items)
    found, rows = [], []
    for (text, wanted), sims in zip(checks.queries, similarity):
        order = sorted(range(len(keys)), key=lambda i: -sims[i])
        rank = next(r for r, i in enumerate(order, 1) if keys[i] in wanted)
        found.append(rank)
        rows.append({"query": text, "rank": rank, "first": keys[order[0]]})
    n = len(found)
    threshold, recall = fit(similarity, checks)
    return {
        "queries": n,
        "items": len(keys),
        "top1": round(100.0 * sum(r == 1 for r in found) / n, 2),
        f"top{TOP}": round(100.0 * sum(r <= TOP for r in found) / n, 2),
        "mrr": round(sum(1.0 / r for r in found) / n, 4),
        "threshold": threshold,
        "recall_at_threshold": recall,
        "misses": [r for r in rows if r["rank"] > 1],
    }


def fit(similarity: Sequence[Sequence[float]], checks: Checks,
        precision: float = PRECISION) -> tuple[float | None, float]:
    """The lowest score at which, of all (query, item) pairs scoring at least that much, a [precision] share are
    wanted, and the share of wanted pairs it keeps: the cut a phone uses to show an item as meaning the search.
    None when no score reaches [precision]."""
    keys = list(checks.items)
    pairs = sorted(((sims[i], keys[i] in wanted) for (_, wanted), sims in zip(checks.queries, similarity)
                    for i in range(len(keys))), reverse=True)
    total = sum(good for _, good in pairs)
    best, kept, good = None, 0.0, 0
    for n, (score, right) in enumerate(pairs, 1):
        good += right
        if good / n >= precision and right:
            best, kept = score, good / total
    return (None if best is None else round(best, 4)), round(kept, 4)


def model(scorer, checks: Checks) -> dict:
    """[scorer] is a `veya_model.evaluate.Scorer`; queries are normalised as Veya normalises requests."""
    from veya_model.matcher import english

    normalize = english().normalize
    q = scorer.requests([normalize(text) for text, _ in checks.queries])[0]
    items = scorer.cards(list(checks.items.values()))
    return score((q @ items.T).tolist(), checks)


def teacher(name: str, checks: Checks) -> dict:
    """The teacher's own ranking: queries embedded as `query:`, items as `passage:`; several teachers ("a,b")
    score by the mean of their cosines."""
    import numpy as np

    from veya_model.teacher import Teacher

    total = None
    for one in name.split(","):
        t = Teacher(one)
        sims = t.embed([text for text, _ in checks.queries], "request") @ t.embed(list(checks.items.values()), "card").T
        total = sims if total is None else total + sims
    return score(np.asarray(total).tolist(), checks)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m veya_model.search", description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path, nargs="?")
    parser.add_argument("--teacher", help="score this teacher instead of a run")
    parser.add_argument("--checks", type=Path, default=SEARCH_CHECKS)
    args = parser.parse_args(argv)
    checks = load(args.checks)
    if args.teacher:
        result = teacher(args.teacher, checks)
    elif args.run:
        from veya_model.evaluate import Scorer

        result = model(Scorer(args.run), checks)
    else:
        parser.error("give a run or --teacher")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
