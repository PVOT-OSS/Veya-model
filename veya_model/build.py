# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Builds the phase-1 data set into data/generated/: cards, request–action pairs, splits, hard negatives,
the contamination check and the data card.

    python3 -m veya_model.external fetch          # once: the pinned public data sets into data/cache/
    python3 -m veya_model.build --seed 1          # everything, the same bytes for the same seed
    python3 -m veya_model.build --no-external     # only Veya's lexicon, no downloads needed

Files (JSON Lines unless noted):

| File | Content |
| --- | --- |
| `cards.json` | every action card, `held_out` marking actions absent from training |
| `<split>.jsonl` | `train`, `validation`, `test`, `test_unseen`: `{text, action, slots, source, origin, template}` |
| `negatives_<split>.jsonl` | `{text, action, negative, kind[, card][, slots]}` |
| `ambiguous_<split>.jsonl` | `train`, `validation`, `test`: `{text, actions}`, requests where Veya asks which of two actions (`ambiguity.py`) |
| `report.json` | counts, mapping outcomes, cleaning, confusable pairs, contamination |
| `data-card.md` | the data card (also written to `--card`) |
| `SHA256SUMS` | checksums of the files above |
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from veya_model import ambiguity, external
from veya_model.ambiguity import Ambiguous
from veya_model.cards import NONE, Card, card_action, cards
from veya_model.contamination import DEFAULT_N, Index, Overlap, measure
from veya_model.dataset import (
    DEFAULT_HELD_OUT,
    EVAL_SPLITS,
    SPLITS,
    TEST_UNSEEN,
    TRAIN,
    VEYA,
    Cleaning,
    Row,
    clean,
    split_external,
    split_veya,
    template,
    veya_rows,
)
from veya_model.expand import SlotValues, expander
from veya_model.negatives import KINDS, Negative, confusion, negatives, value_pool

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/generated"
DEFAULT_SEED = 1
DEFAULT_PER_PHRASE = 40


@dataclass
class Build:
    seed: int
    per_phrase: int
    held_out: tuple[str, ...]
    sources: tuple[str, ...]
    cards: list[Card]
    rows: list[Row]
    negatives: dict[str, list[Negative]]
    cleaning: Cleaning
    mapping: dict[str, Counter]
    confusion: Counter
    contamination: dict[tuple[str, str], Overlap]
    expander_report: dict = field(default_factory=dict)
    ambiguous: list[Ambiguous] = field(default_factory=list)


def card_templates(built: Iterable[Card]) -> set[tuple[str, str]]:
    """(action, template) of every card example: these phrasings are shown to the model, so they train.
    Card examples are templates already: `{slot}` marks where a value goes."""
    return {(card.action, example) for card in built for example in card.examples}


def build(
    seed: int = DEFAULT_SEED,
    per_phrase: int = DEFAULT_PER_PHRASE,
    held_out: Sequence[str] = DEFAULT_HELD_OUT,
    sources: Sequence[str] = external.EXTERNAL,
    cache: Path = external.CACHE,
) -> Build:
    gen = expander(seed=seed)
    matcher = gen.matcher
    built = cards(matcher)
    by_id = {c.action: c for c in built}
    unknown = set(held_out) - set(by_id)
    if unknown:
        raise KeyError(f"Held-out actions without a card: {sorted(unknown)}")
    pinned = card_templates(c for c in built if c.action not in held_out)
    # Rows are labelled with the card they belong to (compose.email.address answers on compose.email's card).
    lexicon = [replace(r, action=card_action(r.action)) for r in veya_rows(gen, per_phrase)]
    rows = split_veya(lexicon, held_out, seed, pinned)

    manifest = external.sources()
    mapping: dict[str, Counter] = {}
    for name in sources:
        files = external.read(external.pin(name, manifest), cache)
        table = external.mapping(name, matcher.intents)
        mapped, mapping[name] = external.apply(name, external.load(name, files, seed), table, matcher)
        rows += split_external([replace(r, action=card_action(r.action)) for r in mapped], held_out)

    examples = {e for c in built for e in c.examples}
    rows, cleaning = clean(rows, examples)

    table = confusion(matcher, (r for r in rows if r.source == VEYA), gen.report)
    pool = value_pool(SlotValues())
    seen = (set(by_id) - set(held_out)) | {NONE}  # a near miss may leave nothing to do
    eval_templates = {(r.action, r.template) for r in rows if r.split != TRAIN}
    train_templates = {(r.action, r.template) for r in rows if r.split == TRAIN}
    eval_texts = {r.text for r in rows if r.split != TRAIN}
    train_texts = {r.text for r in rows if r.split == TRAIN} | examples
    made: dict[str, list[Negative]] = {}
    for split in SPLITS:
        allowed = (set(by_id) | {NONE}) if split == TEST_UNSEEN else seen
        train = split == TRAIN
        members = [r for r in rows if r.split == split]
        made[split] = negatives(
            matcher,
            members,
            by_id,
            table,
            pool,
            allowed,
            seed,
            eval_templates if train else train_templates,
            eval_texts if train else train_texts | {n.text for n in made[TRAIN]},
        )

    trained = [r.text for r in rows if r.split == TRAIN]
    trained += [n.text for n in made[TRAIN]]
    trained += [e for c in built if c.action not in held_out for e in c.examples]
    index = Index(trained, max(DEFAULT_N))
    contamination: dict[tuple[str, str], Overlap] = {}
    for split in EVAL_SPLITS:
        members = [r for r in rows if r.split == split]
        contamination[(split, "all")] = measure(index, (r.text for r in members))
        for source in sorted({r.source for r in members}):
            contamination[(split, source)] = measure(index, (r.text for r in members if r.source == source))
        contamination[(split, "negatives")] = measure(index, (n.text for n in made[split] if n.kind == "near_miss"))

    asked = ambiguity.build(seed, exclude={r.text: r.split for r in rows})

    return Build(
        seed,
        per_phrase,
        tuple(held_out),
        tuple(sources),
        built,
        rows,
        made,
        cleaning,
        mapping,
        table,
        contamination,
        {
            "kept": sum(gen.report.kept.values()),
            "dropped": sum(gen.report.dropped.values()),
            "repeats": sum(gen.report.repeats.values()),
        },
        asked,
    )


# ---------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------


def _jsonl(records: Iterable[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)


def _share(part: int, whole: int) -> str:
    return f"{part} ({100 * part / whole:.1f}%)" if whole else "0"


def report(b: Build) -> dict:
    per_split = {s: Counter(r.action for r in b.rows if r.split == s) for s in SPLITS}
    by_source = {s: Counter(r.source for r in b.rows if r.split == s) for s in SPLITS}
    return {
        "seed": b.seed,
        "per_phrase": b.per_phrase,
        "held_out": list(b.held_out),
        "sources": list(b.sources),
        "expander": b.expander_report,
        "rows": {s: dict(sorted(c.items())) for s, c in per_split.items()},
        "rows_by_source": {s: dict(sorted(c.items())) for s, c in by_source.items()},
        "negatives": {s: dict(sorted(Counter(n.kind for n in b.negatives[s]).items())) for s in SPLITS},
        "cleaning": {
            kind: {f"{src}/{split}": n for (src, split), n in sorted(getattr(b.cleaning, kind).items())}
            for kind in ("conflicts", "duplicates", "card_examples")
        },
        "mapping": {
            name: [{"label": l, "outcome": o, "answer": a, "rows": n} for (l, o, a), n in sorted(c.items())]
            for name, c in b.mapping.items()
        },
        "confusable": [{"action": a, "other": o, "count": n} for (a, o), n in sorted(b.confusion.items())],
        "ambiguous": {
            split: dict(sorted(Counter("+".join(a.actions) for a in b.ambiguous if a.split == split).items()))
            for split in ambiguity.SHARES
        },
        "contamination": {f"{split}/{src}": o.to_json() for (split, src), o in b.contamination.items()},
    }


def data_card(b: Build, sums: Mapping[str, str], root: Path = ROOT) -> str:
    veya = tomllib.loads((root / "veya.toml").read_text(encoding="utf-8"))["veya"]
    manifest = external.sources(root / "data/sources.toml")
    order = [c.action for c in b.cards] + [NONE]
    # REUSE-IgnoreStart: the data card's own header, not this file's
    lines = [
        "<!--",
        "SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>",
        "SPDX-License-Identifier: Apache-2.0",
        "-->",
        # REUSE-IgnoreEnd
        "",
        "# Data card: phase 1 (request–action pairs)",
        "",
        "Generated by `python3 -m veya_model.build"
        + f" --seed {b.seed} --per-phrase {b.per_phrase}"
        + ("" if b.sources else " --no-external")
        + ("" if b.held_out == DEFAULT_HELD_OUT else f" --held-out {','.join(b.held_out)}")
        + "`; the same command gives the same bytes (checksums at the end). Nothing here is written by hand: "
        "rebuild it instead of editing it.",
        "",
        "## Sources",
        "",
        "| Source | Licence | Use | Revision | Read from |",
        "| --- | --- | --- | --- | --- |",
        f"| veya-lexicon | {manifest['veya-lexicon']['licence']} | train | Veya `{veya['commit']}` | "
        f"`data/lexicon/en.lex` (committed snapshot) |",
    ]
    for name in b.sources:
        p = external.pin(name, manifest)
        lines.append(
            f"| {name} | {p.licence} | {manifest[name]['use']} | `{p.revision}` | {p.download} "
            f"({len(p.files)} files, SHA-256 pinned in `data/sources.toml`) |"
        )
    lines += [
        "",
        "No text in this data set was generated by a model: sentences come from Veya's phrase rules and the "
        "expander's value tables, labels from Veya's matcher and the reviewed mappings in `data/mappings/`. "
        "Attribution: MASSIVE (FitzGerald et al., 2022; CC BY 4.0, from SLURP), CLINC150 (Larson et al., 2019; "
        "CC BY 3.0), SNIPS (Coucke et al., 2018; CC0 1.0).",
        "",
        "## Splits",
        "",
        "- Lexicon sentences are split by **template** (the sentence with slot values replaced by `{slot}`), per "
        "action: about 15% of templates to test, 10% to validation, the rest to train; templates shown on action "
        "cards always train. A test phrasing never appears in train with other values.",
        "- Public data sets keep their own splits (SNIPS: a seeded tenth of train becomes validation, its "
        "`validate` files are test).",
        f"- **Held-out actions** ({', '.join(f'`{a}`' for a in b.held_out)}) are absent from train and "
        "validation, from every source and from every hard negative there; their rows form `test_unseen`, "
        "where the model sees them only as cards.",
        "- A text labelled with two actions is dropped everywhere; a text is kept once, in its first split "
        "(train, validation, test, test_unseen); evaluation rows equal to a card example are dropped.",
        "",
        "| Split | " + " | ".join(["all", VEYA, *b.sources]) + " |",
        "| --- | " + " | ".join("---:" for _ in range(2 + len(b.sources))) + " |",
    ]
    for split in SPLITS:
        members = [r for r in b.rows if r.split == split]
        counts = Counter(r.source for r in members)
        lines.append(f"| {split} | {len(members)} | " + " | ".join(str(counts[s]) for s in [VEYA, *b.sources]) + " |")
    lines += [
        "",
        f"Expander: {b.expander_report['kept']} sentences kept, {b.expander_report['dropped']} dropped by the "
        f"matcher, {b.expander_report['repeats']} repeats. Cleaning dropped {sum(b.cleaning.conflicts.values())} "
        f"rows with conflicting labels, {sum(b.cleaning.duplicates.values())} repeats and "
        f"{sum(b.cleaning.card_examples.values())} evaluation rows equal to a card example.",
        "",
        "## Rows per action",
        "",
        "| Action | " + " | ".join(SPLITS) + " |",
        "| --- | " + " | ".join("---:" for _ in SPLITS) + " |",
    ]
    per = defaultdict(Counter)
    for row in b.rows:
        per[row.action][row.split] += 1
    for action in order:
        mark = " (held out)" if action in b.held_out else ""
        lines.append(f"| `{action}`{mark} | " + " | ".join(str(per[action][s]) for s in SPLITS) + " |")
    lines += ["", "## Public data mapped to Veya's actions", ""]
    if not b.sources:
        lines.append("Not included in this build (`--no-external`).")
    for name in b.sources:
        outcomes = external.outcomes(b.mapping[name])
        total = sum(outcomes.values())
        lines += [f"**{name}** ({total} examples)", ""]
        lines += [f"- {o}: {_share(n, total)}" for o, n in sorted(outcomes.items(), key=lambda x: (-x[1], x[0]))]
        answered = Counter()
        for (_, outcome, answer), n in b.mapping[name].items():
            if outcome.startswith("dropped"):
                answered[answer] += n
        top = ", ".join(f"`{a}` {n}" for a, n in sorted(answered.items(), key=lambda x: (-x[1], x[0]))[:8])
        lines += [f"- what Veya's rules answered for dropped rows: {top}", ""]
    lines += [
        "## Hard negatives",
        "",
        "From Veya's lexicon only (`veya_model/negatives.py`): `confusable` (other actions whose phrases match the "
        "request), `slot_kind` (the request's card with one slot's kind swapped), `near_miss` (one slot value "
        "swapped so Veya's rules answer differently, labelled with that answer), `excluded` (a word the phrase refuses "
        "put before a slot, \"email from sam\", labelled likewise).",
        "",
        "| Split | " + " | ".join(KINDS) + " |",
        "| --- | " + " | ".join("---:" for _ in KINDS) + " |",
    ]
    for split in SPLITS:
        kinds = Counter(n.kind for n in b.negatives[split])
        lines.append(f"| {split} | " + " | ".join(str(kinds[k]) for k in KINDS) + " |")
    top_pairs = sorted(b.confusion.items(), key=lambda x: (-x[1], x[0]))[:12]
    lines += ["", "Most confusable pairs: " + ", ".join(f"`{a}`→`{o}` {n}" for (a, o), n in top_pairs) + "."]
    lines += [
        "",
        "## Ambiguous requests",
        "",
        "Requests where Veya's rules ask which of two actions the user means (`veya_model/ambiguity.py`): every "
        "phrase expanded with every action's slot values, kept when the matcher answers `ambiguous` and no "
        "unmirrored handler check could decide. Split by text, 40/30/30; used to fit and test the clarify margin. "
        "Training also gets every further ambiguous sentence a larger draw finds (texts of validation and test "
        "excluded).",
        "",
        "| Split | Rows | Actions offered |",
        "| --- | ---: | --- |",
    ]
    for split in ambiguity.SHARES:
        members = [a for a in b.ambiguous if a.split == split]
        offered = Counter(" / ".join(f"`{x}`" for x in a.actions) for a in members)
        lines.append(f"| {split} | {len(members)} | " + ", ".join(f"{k} {n}" for k, n in sorted(offered.items())) + " |")
    ns = DEFAULT_N
    lines += [
        "",
        "## Contamination",
        "",
        "Word n-gram overlap of each evaluation set with everything training sees (train rows, train hard "
        "negatives, examples on the cards of trained actions). `exact`: whole text in training; `overlap n`: "
        "shares an n-gram; `covered n`: every n-gram is in training (a row shorter than n is one n-gram).",
        "",
        "| Split | Rows from | Rows | exact | " + " | ".join(f"overlap {n} | covered {n}" for n in ns) + " |",
        "| --- | --- | ---: | ---: | " + " | ".join("---: | ---:" for _ in ns) + " |",
    ]
    for (split, source), o in b.contamination.items():
        cells = " | ".join(f"{_share(o.overlap[n], o.rows)} | {_share(o.covered[n], o.rows)}" for n in ns)
        lines.append(f"| {split} | {source} | {o.rows} | {o.exact} | {cells} |")
    lines += [
        "",
        "## Distillation inputs",
        "",
        "Not rows of this data set: unlabelled words and phrases a training run may embed with the teacher for "
        "relational distillation (`veya_model/phrases.py`, `--rkd-sets`), so that the student keeps the teacher's "
        "neighbours for words no training request contains. Normalised like requests, 1–12 words, and never equal "
        "to a validation or test request; `python3 -m veya_model.phrases` reports their n-gram overlap with the "
        "test splits.",
        "",
        "| Set | Source | Licence | Revision |",
        "| --- | --- | --- | --- |",
        "| words | whole words of the teacher's tokenizer vocabulary (`data/teachers.toml`) | MIT | pinned teacher |",
    ]
    for set_name, source in (("wordnet", "open-english-wordnet"), ("dialogue", "taskmaster"), ("dialogue", "multiwoz")):
        if source in manifest:
            lines.append(f"| {set_name} | {source} ({', '.join(manifest[source].get('files', {}))}) | "
                         f"{manifest[source]['licence']} | `{manifest[source].get('revision', '')}` |")
    lines += [
        "",
        "Attribution: Open English WordNet (McCrae et al.; CC BY 4.0) and Princeton WordNet (WordNet licence), "
        "Taskmaster-1 (Byrne et al., 2019; CC BY 4.0), MultiWOZ 2.1 (Eric et al., 2019; MIT).",
    ]
    lines += ["", "## Files", "", "| File | SHA-256 |", "| --- | --- |"]
    lines += [f"| `{name}` | `{digest}` |" for name, digest in sums.items()]
    return "\n".join(lines) + "\n"


def write(b: Build, out: Path, card: Path | None = None) -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=True)
    held = set(b.held_out)
    files: dict[str, str] = {
        "cards.json": json.dumps(
            [{**c.to_json(), "held_out": c.action in held} for c in b.cards], ensure_ascii=False, indent=1
        )
        + "\n"
    }
    for split in SPLITS:
        files[f"{split}.jsonl"] = _jsonl(r.to_json() for r in b.rows if r.split == split)
        files[f"negatives_{split}.jsonl"] = _jsonl(n.to_json() for n in b.negatives[split])
    for split in ambiguity.SHARES:
        files[f"ambiguous_{split}.jsonl"] = _jsonl(a.to_json() for a in b.ambiguous if a.split == split)
    files["report.json"] = json.dumps(report(b), ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    sums = {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in files.items()}
    files["data-card.md"] = data_card(b, sums)
    sums["data-card.md"] = hashlib.sha256(files["data-card.md"].encode("utf-8")).hexdigest()
    files["SHA256SUMS"] = "".join(f"{digest}  {name}\n" for name, digest in sums.items())
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    if card is not None:
        card.write_text(files["data-card.md"], encoding="utf-8")
    return sums


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m veya_model.build", description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--per-phrase", type=int, default=DEFAULT_PER_PHRASE, help="lexicon sentences per phrase")
    parser.add_argument("--held-out", default=",".join(DEFAULT_HELD_OUT), help="comma-separated actions")
    parser.add_argument("--no-external", action="store_true", help="only Veya's lexicon")
    parser.add_argument("--cache", type=Path, default=external.CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--card", type=Path, help="also write the data card here (e.g. docs/data-card.md)")
    args = parser.parse_args(argv)
    held_out = tuple(a for a in args.held_out.split(",") if a)
    sources = () if args.no_external else external.EXTERNAL
    try:
        b = build(args.seed, args.per_phrase, held_out, sources, args.cache)
    except (FileNotFoundError, external.IntegrityError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    write(b, args.out, args.card)
    for split in SPLITS:
        members = [r for r in b.rows if r.split == split]
        actions = len({r.action for r in members})
        print(f"{split:<12} {len(members):>6} rows, {actions:>3} actions, {len(b.negatives[split]):>6} negatives")
    for (split, source), o in b.contamination.items():
        if source == "all":
            print(f"{split:<12} exact {o.exact}, " + ", ".join(f"overlap@{n} {_share(o.overlap[n], o.rows)}" for n in o.overlap))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
