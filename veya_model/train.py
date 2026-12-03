# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Trains the dual encoder in three stages (docs/roadmap.md) on the phase-1 files, on CPU.

    python3 -m veya_model.build --seed 1                 # once: data/generated/
    .venv/bin/python -m veya_model.train --seed 1 --out runs/proto

1. **Broad pairs**: public requests against cards of their own data set's intents (`pairs.BroadCards`), with
   in-batch candidate cards; bidirectional InfoNCE (request → card, and card → its requests).
2. **Hard negatives**: requests from `negatives_train.jsonl` against all of Veya's seen cards plus the
   look-alike card each must not pick (slot kinds swapped, confusable intents, near-miss values), half of every
   batch plain Veya pairs; a pairwise term on each (request, right card, wrong card).
3. **Veya data with replay**: `train.jsonl` against Veya's seen cards, with a share of stage-1 batches replayed.

The slot tagger trains in stages 2 and 3 on rows that carry slot spans (Veya's lexicon). Writes `model.pt`,
`config.json`, `tokenizer.json`, `tags.json`, `train.json` (settings, losses, timings) and `stage1/` (the model
after stage 1, for the forgetting check) to `--out`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from veya_model import encoder
from veya_model.cards import NONE
from veya_model.encoder import CARD_LENGTH, REQUEST_LENGTH, Config, DualEncoder
from veya_model.pairs import (
    GENERATED,
    BroadCards,
    BroadPair,
    Data,
    bio,
    bio_tags,
    broad_pairs,
    tainted_labels,
    vary,
)

VEYA = "veya-lexicon"
MIN_EXAMPLES = 3  # a public label needs this many training requests to make a card


@dataclass
class Settings:
    seed: int = 1
    vocab: int = 8000
    dim: int = 192
    layers: int = 4
    heads: int = 4
    ff: int = 768
    batch: int = 128
    broad_candidates: int = 48
    stage1_steps: int = 3000
    stage2_steps: int = 800
    stage3_steps: int = 2500
    lr1: float = 1e-3
    lr2: float = 3e-4
    lr3: float = 3e-4
    warmup: int = 200
    replay: float = 0.4
    vary: float = 0.3
    slot_weight: float = 0.5
    pair_weight: float = 0.5
    sampling_power: float = 0.5  # rows drawn with probability ∝ (rows of their action) ** (power - 1)
    threads: int = 8  # faster than 12 or 24 for a model this small (measured on 24 cores)


class Sampler:
    """Draws rows so that an action with n rows is drawn ∝ n ** power, not ∝ n."""

    def __init__(self, rows: Sequence, key: Callable, power: float, rng: random.Random):
        self.rows = list(rows)
        counts = Counter(key(r) for r in self.rows)
        self.weights = [counts[key(r)] ** (power - 1.0) for r in self.rows]
        self.rng = rng

    def draw(self, n: int) -> list:
        return self.rng.choices(self.rows, weights=self.weights, k=n)


def schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def contrastive(logits: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
    """Bidirectional InfoNCE. Rows are requests, columns candidate cards; gold[i] is request i's card. Card →
    request averages over all of a card's requests in the batch (several requests share a card)."""
    forward = F.cross_entropy(logits, gold)
    log_p = torch.log_softmax(logits, dim=0)  # over requests, per card
    picked = log_p[torch.arange(len(gold)), gold]
    columns = gold.unique()
    per_card = torch.stack([picked[gold == c].mean() for c in columns])
    return 0.5 * (forward - per_card.mean())


class Trainer:
    def __init__(self, s: Settings, data: Data, out: Path, init: Path | None = None):
        self.s = s
        self.data = data
        self.out = out
        self.rng = random.Random(s.seed)
        torch.manual_seed(s.seed)
        torch.set_num_threads(s.threads)

        held = data.held_out
        self.cards = data.seen_cards()
        self.card_actions = list(self.cards)
        train = data.splits["train"]
        tainted = tainted_labels(data.splits, held)
        pairs = broad_pairs((r for r in train if r["source"] != VEYA), excluded=tainted)
        sizes = Counter(p.action for p in pairs)
        self.broad = [p for p in pairs if p.action == NONE or sizes[p.action] >= MIN_EXAMPLES]
        self.broad_cards = BroadCards(self.broad)
        self.excluded_labels = sorted(tainted)
        self.veya_rows = [r for r in train if r["action"] in self.cards]
        self.negatives = [n for n in data.negatives["train"] if n["action"] in self.cards]

        names = sorted({slot["name"] for c in data.cards for slot in c["slots"]})
        self.tags = bio_tags(names)

        self.init = init
        if init is not None:  # continue from a saved model (e.g. another run's stage1/), with its tokenizer
            self.model, self.tok, tags = encoder.load(init)
            if tags != self.tags:
                raise ValueError(f"{init} was trained with other slot tags")
        else:
            corpus = [r["text"] for r in train] + list(self.cards.values())
            corpus += [self.broad_cards.card(a) for a in self.broad_cards.actions]
            self.tok = encoder.train_tokenizer(corpus, s.vocab)
            config = Config(
                vocab=self.tok.get_vocab_size(), dim=s.dim, layers=s.layers, heads=s.heads, ff=s.ff, tags=len(self.tags)
            )
            self.model = DualEncoder(config)
        self.log: dict = {"settings": asdict(self.s), "init": str(init) if init else None, "stages": {}}

    # --- batches -------------------------------------------------------------------------------

    def _requests(self, texts: Sequence[str], slots: Sequence):
        ids, mask, offsets = encoder.encode(self.tok, texts, REQUEST_LENGTH)
        tags = torch.full(ids.shape, -100, dtype=torch.long)
        for i, (offs, sl) in enumerate(zip(offsets, slots)):
            if sl is not None:
                tags[i] = torch.tensor(bio(offs, sl, self.tags))
        return ids, mask, tags

    def _cards(self, texts: Sequence[str]):
        ids, mask, _ = encoder.encode(self.tok, texts, CARD_LENGTH)
        return ids, mask

    def _forward(self, texts, slots, card_texts, gold):
        ids, mask, tags = self._requests(texts, slots)
        q, slot_logits = self.model.request(ids, mask)
        cids, cmask = self._cards(card_texts)
        a = self.model.action(cids, cmask)
        logits = self.model.scale() * q @ a.T
        gold = torch.tensor(gold)
        loss = contrastive(logits, gold)
        slot_loss = torch.tensor(0.0)
        if (tags != -100).any():
            slot_loss = F.cross_entropy(slot_logits.reshape(-1, slot_logits.shape[-1]), tags.reshape(-1), ignore_index=-100)
        return logits, loss, slot_loss

    def broad_step(self):
        rows: list[BroadPair] = self.broad_sampler.draw(self.s.batch)
        labels = list(dict.fromkeys(r.action for r in rows))
        others = [a for a in self.broad_cards.actions if a not in labels]
        labels += self.rng.sample(others, max(0, min(len(others), self.s.broad_candidates - len(labels))))
        if NONE not in labels:
            labels.append(NONE)
        avoid = {r.text for r in rows}
        card_texts = [self.broad_cards.card(a, self.rng, avoid) for a in labels]
        index = {a: i for i, a in enumerate(labels)}
        _, loss, _ = self._forward([r.text for r in rows], [None] * len(rows), card_texts, [index[r.action] for r in rows])
        return loss, {"contrastive": loss.item()}

    def veya_step(self, rows: list[dict], vary_p: float, negatives: list[dict] = ()):
        actions = self.card_actions
        card_texts = [vary(self.cards[a], self.rng) if self.rng.random() < vary_p else self.cards[a] for a in actions]
        index = {a: i for i, a in enumerate(actions)}
        extra: dict[str, int] = {}
        for n in negatives:
            if n["kind"] == "slot_kind" and n["card"] not in extra:
                extra[n["card"]] = len(card_texts)
                card_texts.append(n["card"])
        all_rows = list(rows) + list(negatives)
        texts = [r["text"] for r in all_rows]
        slots = [r.get("slots") for r in all_rows]
        gold = [index[r["action"]] for r in all_rows]
        logits, loss, slot_loss = self._forward(texts, slots, card_texts, gold)
        parts = {"contrastive": loss.item(), "slots": slot_loss.item()}
        total = loss + self.s.slot_weight * slot_loss
        if negatives:
            start = len(rows)
            wrong = [extra[n["card"]] if n["kind"] == "slot_kind" else index[n["negative"]] for n in negatives]
            sub = logits[start:]
            right_scores = sub[torch.arange(len(negatives)), torch.tensor(gold[start:])]
            wrong_scores = sub[torch.arange(len(negatives)), torch.tensor(wrong)]
            pair = F.cross_entropy(torch.stack([right_scores, wrong_scores], 1), torch.zeros(len(negatives), dtype=torch.long))
            parts["pairs"] = pair.item()
            total = total + self.s.pair_weight * pair
        return total, parts

    # --- stages --------------------------------------------------------------------------------

    def run_stage(self, name: str, steps: int, lr: float, step_fn: Callable):
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: schedule(i, steps, min(self.s.warmup, steps // 5)))
        start = time.time()
        sums: dict[str, float] = defaultdict(float)
        history = []
        for i in range(steps):
            loss, parts = step_fn()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                sums[k] += v
            if (i + 1) % 100 == 0 or i + 1 == steps:
                n = 100 if (i + 1) % 100 == 0 else (i + 1) % 100
                avg = {k: round(v / n, 4) for k, v in sums.items()}
                history.append({"step": i + 1, **avg})
                print(f"[{name}] {i + 1}/{steps} {avg} {time.time() - start:.0f}s", file=sys.stderr, flush=True)
                sums.clear()
        self.log["stages"][name] = {"steps": steps, "lr": lr, "seconds": round(time.time() - start, 1), "history": history}
        self.model.eval()

    def train(self) -> None:
        s = self.s
        self.broad_sampler = Sampler(self.broad, lambda r: r.action, s.sampling_power, self.rng)
        veya = Sampler(self.veya_rows, lambda r: r["action"], s.sampling_power, self.rng)
        hard = Sampler(self.negatives, lambda r: (r["kind"], r["action"]), s.sampling_power, self.rng)

        if s.stage1_steps:
            self.run_stage("stage1", s.stage1_steps, s.lr1, self.broad_step)
            encoder.save(self.model, self.tok, self.tags, self.out / "stage1")

        half = s.batch // 2
        self.run_stage("stage2", s.stage2_steps, s.lr2, lambda: self.veya_step(veya.draw(half), 0.0, hard.draw(half)))

        def stage3():
            if self.rng.random() < s.replay:
                return self.broad_step()
            return self.veya_step(veya.draw(s.batch), s.vary)

        self.run_stage("stage3", s.stage3_steps, s.lr3, stage3)
        encoder.save(self.model, self.tok, self.tags, self.out)

    def summary(self) -> dict:
        return {
            **self.log,
            "data": {
                "broad_pairs": len(self.broad),
                "broad_labels": len(self.broad_cards.actions),
                "broad_labels_excluded_held_out": self.excluded_labels,
                "veya_pairs": len(self.veya_rows),
                "hard_negatives": len(self.negatives),
                "hard_negative_kinds": dict(Counter(n["kind"] for n in self.negatives)),
                "seen_cards": len(self.cards),
                "tags": len(self.tags),
                "vocab": self.tok.get_vocab_size(),
            },
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "torch": torch.__version__,
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=GENERATED)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="start from this saved model (skip stage 1 with --stage1-steps 0)")
    for field, default in asdict(Settings()).items():
        parser.add_argument("--" + field.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args(argv)
    settings = Settings(**{k: getattr(args, k) for k in asdict(Settings())})
    args.out.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(settings, Data.load(args.data), args.out, args.init)
    trainer.train()
    (args.out / "train.json").write_text(json.dumps(trainer.summary(), indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
