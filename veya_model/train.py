# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Trains the dual encoder in three stages (docs/roadmap.md) on the phase-1 files, on CPU.

    python3 -m veya_model.build --seed 1                 # once: data/generated/
    python3 -m veya_model.teacher fetch                  # once: the pinned distillation teacher
    .venv/bin/python -m veya_model.train --seed 1 --out runs/p21

1. **Broad pairs**: public requests against cards of their own data set's intents (`pairs.BroadPool`), with
   in-batch candidate cards; bidirectional InfoNCE. CLINC150's out-of-scope requests target `none`.
2. **Hard negatives**: requests from `negatives_train.jsonl` against Veya's seen cards plus each look-alike card,
   half of every batch plain Veya pairs; a pairwise term on each (request, right card, wrong card).
3. **Veya data with replay**: `train.jsonl`, Veya's own test sentences (a fixed component) and the requests where
   Veya asks (soft targets on both actions) against Veya's seen cards, each drawn from `pairs.CardPool` (the real
   card, a variant or a renamed synthetic card). In every batch some actions leave the candidates and their
   requests then target `none` (leave-out), so a sibling card must not absorb a request it does not fit. A share
   of batches replays stage 1.

`none` is no card. Its score is a learned constant (`none_score`, a cosine), appended to every row of scores, so
a request is out of scope when no card beats it. With a teacher (`--teacher`), every step also distils
multilingual-e5-small: request and card representations regress onto the teacher's embeddings, and request→card
distributions follow the teacher's (KL). The needs_writer head trains on public requests labelled in
`data/mappings/needs_writer.toml`, the slot tagger on rows with slot spans.

Writes `model.pt`, `config.json`, `tokenizer.json`, `tags.json`, `train.json` and `stage1/` to `--out`.
"""

from __future__ import annotations

import argparse
import hashlib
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
from veya_model.matcher import english
from veya_model.pairs import (
    GENERATED,
    BroadCards,
    BroadPool,
    CardPool,
    Data,
    WriterLabels,
    bio,
    bio_tags,
    broad_pairs,
    routing,
    tainted_labels,
    templates,
)

ROOT = Path(__file__).resolve().parent.parent
VEYA = "veya-lexicon"
MIN_EXAMPLES = 3  # a public label needs this many training requests to make a card
TEACHER_CACHE = ROOT / "data/cache/teacher-embeddings"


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
    stage1_steps: int = 2500
    stage2_steps: int = 600
    stage3_steps: int = 3000
    lr1: float = 1e-3
    lr2: float = 3e-4
    lr3: float = 3e-4
    warmup: int = 200
    replay: float = 0.3
    slot_weight: float = 0.5
    pair_weight: float = 0.5
    sampling_power: float = 0.5  # rows drawn with probability ∝ (rows of their action) ** (power - 1)
    card_real: float = 0.4  # stage 3: share of cards shown exactly as Veya builds them
    card_synthetic: float = 0.3  # ... renamed synthetic cards (the rest: variants)
    leave_out: float = 0.1  # stage 3: share of actions left out of each batch's candidates
    routing_rows: int = 16  # stage 3: Veya's test sentences in every Veya batch
    ambiguous_rows: int = 6  # stage 3: requests where Veya asks, in every Veya batch
    teacher: str = "multilingual-e5-small"  # "" to train without distillation
    kd_weight: float = 0.5
    kd_temperature: float = 0.02
    embed_weight: float = 1.0
    writer_weight: float = 0.2
    threads: int = 8  # faster than 12 or 24 for a model this small (measured on 24 cores)


class Sampler:
    """Draws rows so that an action with n rows is drawn ∝ n ** power, not ∝ n."""

    def __init__(self, rows: Sequence, key: Callable, power: float, rng: random.Random):
        self.rows = list(rows)
        counts = Counter(key(r) for r in self.rows)
        self.weights = [counts[key(r)] ** (power - 1.0) for r in self.rows]
        self.rng = rng

    def draw(self, n: int) -> list:
        return self.rng.choices(self.rows, weights=self.weights, k=n) if self.rows else []


def schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def contrastive(logits: torch.Tensor, target: torch.Tensor, none_column: int) -> torch.Tensor:
    """Bidirectional InfoNCE with soft targets. Rows are requests; columns candidate cards and, last, `none`.
    target[i] is a distribution over the columns. Card → request averages, per card, over the rows whose target
    is wholly that card (several requests share a card); `none` has no card side."""
    forward = -(target * torch.log_softmax(logits, dim=1)).sum(1).mean()
    hard = target.max(1)
    rows = ((hard.values > 0.999) & (hard.indices != none_column)).nonzero().squeeze(1)
    if len(rows) == 0:
        return forward
    log_p = torch.log_softmax(logits[rows, :none_column], dim=0)  # over these requests, per card
    gold = hard.indices[rows]
    picked = log_p[torch.arange(len(rows)), gold]
    per_card = torch.stack([picked[gold == c].mean() for c in gold.unique()])
    return 0.5 * (forward - per_card.mean())


def _fingerprint(texts: Sequence[str], kind: str, name: str) -> str:
    h = hashlib.sha256(f"{name}/{kind}".encode())
    for t in texts:
        h.update(t.encode("utf-8") + b"\0")
    return h.hexdigest()[:24]


def teacher_embeddings(name: str, texts: Sequence[str], kind: str, threads: int) -> torch.Tensor:
    """The teacher's embeddings of [texts], cached by content in data/cache/teacher-embeddings/."""
    import numpy as np

    TEACHER_CACHE.mkdir(parents=True, exist_ok=True)
    path = TEACHER_CACHE / f"{_fingerprint(texts, kind, name)}.npy"
    if path.exists():
        return torch.from_numpy(np.load(path))
    from veya_model.teacher import Teacher

    start = time.time()
    emb = Teacher(name, threads=threads).embed(list(texts), kind).astype("float32")
    np.save(path, emb)
    print(f"[teacher] {len(texts)} {kind} texts in {time.time() - start:.0f}s", file=sys.stderr, flush=True)
    return torch.from_numpy(emb)


@dataclass(frozen=True)
class _Pair:
    text: str
    action: str


class Trainer:
    def __init__(self, s: Settings, data: Data, out: Path, init: Path | None = None):
        self.s = s
        self.data = data
        self.out = out
        self.rng = random.Random(s.seed)
        torch.manual_seed(s.seed)
        torch.set_num_threads(s.threads)

        held = data.held_out
        self.seen = [c for c in data.cards if not c["held_out"]]
        self.card_actions = [c["action"] for c in self.seen]
        train = data.splits["train"]
        self.writer = WriterLabels()

        tainted = tainted_labels(data.splits, held)
        pairs = broad_pairs((r for r in train if r["source"] != VEYA), excluded=tainted)
        sizes = Counter(p.action for p in pairs)
        writer_of = {r["text"]: self.writer(r) for r in train}
        self.broad = [
            {"text": p.text, "action": p.action, "slots": None, "writer": writer_of.get(p.text)}
            for p in pairs
            if p.action == NONE or sizes[p.action] >= MIN_EXAMPLES
        ]
        self.broad_cards = BroadCards(_Pair(r["text"], r["action"]) for r in self.broad)
        self.broad_pool = BroadPool(self.broad_cards, s.seed)
        self.excluded_labels = sorted(tainted)

        allowed = set(self.card_actions) | {NONE}
        self.veya_rows = [{**r, "writer": self.writer(r)} for r in train if r["action"] in allowed]
        self.routing = [r for r in routing(english().normalize) if r["action"] in allowed]
        self.ambiguous = [r for r in data.ambiguous.get("train", []) if set(r["actions"]) <= set(self.card_actions)]
        self.negatives = [n for n in data.negatives["train"] if n["action"] in allowed]
        self.pool = CardPool(self.seen, templates(train), s.seed)

        names = sorted({slot["name"] for c in data.cards for slot in c["slots"]}
                       | {x["name"] for r in train for x in (r.get("slots") or ())})
        self.tags = bio_tags(names)

        self.teacher = None
        if s.teacher:
            request_texts = sorted({r["text"] for r in [*self.broad, *self.veya_rows, *self.routing, *self.negatives]}
                                   | {r["text"] for r in self.ambiguous})
            card_texts = sorted(set(self.pool.texts()) | set(self.broad_pool.texts())
                                | {n["card"] for n in self.negatives if n["kind"] == "slot_kind"})
            self.teacher = {
                "request": dict(zip(request_texts, range(len(request_texts)))),
                "card": dict(zip(card_texts, range(len(card_texts)))),
                "R": teacher_embeddings(s.teacher, request_texts, "request", max(8, s.threads)),
                "C": teacher_embeddings(s.teacher, card_texts, "card", max(8, s.threads)),
            }

        self.init = init
        width = int(self.teacher["R"].shape[1]) if self.teacher else 0
        if init is not None:  # continue from a saved model (e.g. another run's stage1/), with its tokenizer
            self.model, self.tok, tags = encoder.load(init)
            if tags != self.tags:
                raise ValueError(f"{init} was trained with other slot tags")
            if self.model.config.teacher != width:
                raise ValueError(f"{init} was trained with another teacher width")
        else:
            corpus = [r["text"] for r in train] + [r["text"] for r in self.routing] + self.pool.texts()
            corpus += self.broad_pool.texts()
            self.tok = encoder.train_tokenizer(corpus, s.vocab)
            config = Config(vocab=self.tok.get_vocab_size(), dim=s.dim, layers=s.layers, heads=s.heads, ff=s.ff,
                            tags=len(self.tags), teacher=width)
            self.model = DualEncoder(config)
        self.log: dict = {"settings": asdict(self.s), "init": str(init) if init else None, "stages": {}}

    # --- one contrastive step ------------------------------------------------------------------

    def _step(self, rows: Sequence[dict], card_texts: Sequence[str], targets: Sequence) -> tuple[torch.Tensor, dict]:
        """rows' requests against [card_texts] + `none`. A target is a card index, NONE or {index: weight}."""
        n_cards = len(card_texts)
        ids, mask, offsets = encoder.encode(self.tok, [r["text"] for r in rows], REQUEST_LENGTH)
        tags = torch.full(ids.shape, -100, dtype=torch.long)
        for i, (offs, row) in enumerate(zip(offsets, rows)):
            if row.get("slots") is not None:
                tags[i] = torch.tensor(bio(offs, row["slots"], self.tags))
        q, slot_logits, writer_logit, q_pooled = self.model.request_features(ids, mask)
        cids, cmask, _ = encoder.encode(self.tok, card_texts, CARD_LENGTH)
        a, a_pooled = self.model.action_features(cids, cmask)
        cos = q @ a.T
        logits = self.model.scale() * torch.cat([cos, self.model.none_score.expand(len(rows), 1)], 1)

        target = torch.zeros(len(rows), n_cards + 1)
        for i, t in enumerate(targets):
            if t == NONE:
                target[i, n_cards] = 1.0
            elif isinstance(t, dict):
                for j, w in t.items():
                    target[i, j] = w
            else:
                target[i, t] = 1.0
        loss = contrastive(logits, target, n_cards)
        parts = {"contrastive": loss.item()}
        total = loss

        if (tags != -100).any():
            slot_loss = F.cross_entropy(slot_logits.reshape(-1, slot_logits.shape[-1]), tags.reshape(-1), ignore_index=-100)
            parts["slots"] = slot_loss.item()
            total = total + self.s.slot_weight * slot_loss

        labelled = [i for i, r in enumerate(rows) if r.get("writer") is not None]
        if labelled:
            y = torch.tensor([float(rows[i]["writer"]) for i in labelled])
            w_loss = F.binary_cross_entropy_with_logits(writer_logit[labelled], y)
            parts["writer"] = w_loss.item()
            total = total + self.s.writer_weight * w_loss

        if self.teacher is not None:
            tr = self.teacher["R"][[self.teacher["request"][r["text"]] for r in rows]]
            tc = self.teacher["C"][[self.teacher["card"][t] for t in card_texts]]
            embed = (1 - F.cosine_similarity(self.model.teach_request(q_pooled), tr).mean()) + (
                1 - F.cosine_similarity(self.model.teach_action(a_pooled), tc).mean()
            )
            parts["embed"] = embed.item()
            total = total + self.s.embed_weight * embed
            real = (target[:, n_cards] < 0.5).nonzero().squeeze(1)
            if len(real) and self.s.kd_weight:
                teacher_p = torch.softmax((tr[real] @ tc.T) / self.s.kd_temperature, 1)
                kd = F.kl_div(torch.log_softmax(logits[real, :n_cards], 1), teacher_p, reduction="batchmean")
                parts["kd"] = kd.item()
                total = total + self.s.kd_weight * kd
        return total, parts

    def broad_step(self):
        rows = self.broad_sampler.draw(self.s.batch)
        labels = list(dict.fromkeys(r["action"] for r in rows if r["action"] != NONE))
        others = [a for a in self.broad_cards.actions if a not in labels]
        labels += self.rng.sample(others, max(0, min(len(others), self.s.broad_candidates - len(labels))))
        avoid = {r["text"] for r in rows}
        card_texts = [self.broad_pool.pick(a, self.rng, avoid) for a in labels]
        index = {a: i for i, a in enumerate(labels)}
        return self._step(rows, card_texts, [NONE if r["action"] == NONE else index[r["action"]] for r in rows])

    def hard_step(self, rows: list[dict], negatives: list[dict]):
        card_texts = [self.pool.real[a] for a in self.card_actions]
        index = {a: i for i, a in enumerate(self.card_actions)}
        extra: dict[str, int] = {}
        for n in negatives:
            if n["kind"] == "slot_kind" and n["card"] not in extra:
                extra[n["card"]] = len(card_texts)
                card_texts.append(n["card"])
        all_rows = list(rows) + [{**n, "writer": 0.0 if n["action"] != NONE else None} for n in negatives]
        targets = [NONE if r["action"] == NONE else index[r["action"]] for r in all_rows]
        total, parts = self._step(all_rows, card_texts, targets)
        # pairwise: the right card (or none's score) must beat the look-alike
        ids, mask, _ = encoder.encode(self.tok, [n["text"] for n in negatives], REQUEST_LENGTH)
        q = self.model.request(ids, mask)[0]
        right_texts = [card_texts[index[n["action"]]] if n["action"] != NONE else None for n in negatives]
        wrong_texts = [n["card"] if n["kind"] == "slot_kind" else card_texts[index[n["negative"]]] for n in negatives]
        uniq = list(dict.fromkeys([t for t in right_texts if t] + wrong_texts))
        cids, cmask, _ = encoder.encode(self.tok, uniq, CARD_LENGTH)
        a = self.model.action(cids, cmask)
        at = {t: i for i, t in enumerate(uniq)}
        none = self.model.none_score
        right = torch.stack([(q[i] @ a[at[t]]) if t else none for i, t in enumerate(right_texts)])
        wrong = torch.stack([q[i] @ a[at[t]] for i, t in enumerate(wrong_texts)])
        pair = F.cross_entropy(self.model.scale() * torch.stack([right, wrong], 1),
                               torch.zeros(len(negatives), dtype=torch.long))
        parts["pairs"] = pair.item()
        return total + self.s.pair_weight * pair, parts

    def veya_step(self, rows: list[dict]):
        s = self.s
        left_out = {a for a in self.card_actions if self.rng.random() < s.leave_out}
        present = [a for a in self.card_actions if a not in left_out]
        card_texts = [self.pool.pick(a, self.rng, s.card_real, s.card_synthetic) for a in present]
        index = {a: i for i, a in enumerate(present)}
        rows = list(rows) + self.rng.sample(self.routing, min(s.routing_rows, len(self.routing)))
        targets: list = [index.get(r["action"], NONE) for r in rows]
        for r in self.rng.sample(self.ambiguous, min(s.ambiguous_rows, len(self.ambiguous))):
            inside = [index[a] for a in r["actions"] if a in index]
            if inside:  # Veya asks between these: equal weight on each
                rows.append({"text": r["text"], "slots": None, "writer": 0.0})
                targets.append({i: 1.0 / len(inside) for i in inside})
        return self._step(rows, card_texts, targets)

    # --- stages --------------------------------------------------------------------------------

    def run_stage(self, name: str, steps: int, lr: float, step_fn: Callable):
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: schedule(i, steps, min(self.s.warmup, steps // 5)))
        start = time.time()
        sums: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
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
                counts[k] += 1
            if (i + 1) % 100 == 0 or i + 1 == steps:
                avg = {k: round(v / counts[k], 4) for k, v in sums.items()}
                avg["none_score"] = round(self.model.none_score.item(), 4)
                avg["scale"] = round(self.model.scale().item(), 2)
                history.append({"step": i + 1, **avg})
                print(f"[{name}] {i + 1}/{steps} {avg} {time.time() - start:.0f}s", file=sys.stderr, flush=True)
                sums.clear()
                counts.clear()
        self.log["stages"][name] = {"steps": steps, "lr": lr, "seconds": round(time.time() - start, 1), "history": history}
        self.model.eval()

    def train(self) -> None:
        s = self.s
        self.broad_sampler = Sampler(self.broad, lambda r: r["action"], s.sampling_power, self.rng)
        veya = Sampler(self.veya_rows, lambda r: r["action"], s.sampling_power, self.rng)
        hard = Sampler(self.negatives, lambda r: (r["kind"], r["action"]), s.sampling_power, self.rng)

        if s.stage1_steps:
            self.run_stage("stage1", s.stage1_steps, s.lr1, self.broad_step)
            encoder.save(self.model, self.tok, self.tags, self.out / "stage1")

        half = s.batch // 2
        if s.stage2_steps:
            self.run_stage("stage2", s.stage2_steps, s.lr2, lambda: self.hard_step(veya.draw(half), hard.draw(half)))

        def stage3():
            if self.rng.random() < s.replay:
                return self.broad_step()
            return self.veya_step(veya.draw(s.batch - s.routing_rows - s.ambiguous_rows))

        if s.stage3_steps:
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
                "routing_rows": len(self.routing),
                "ambiguous_rows": len(self.ambiguous),
                "hard_negatives": len(self.negatives),
                "hard_negative_kinds": dict(Counter(n["kind"] for n in self.negatives)),
                "seen_cards": len(self.card_actions),
                "card_pool": len(self.pool.texts()),
                "writer_labels": dict(Counter(str(r.get("writer")) for r in self.veya_rows)),
                "tags": len(self.tags),
                "vocab": self.tok.get_vocab_size(),
            },
            "parameters_shipped": sum(p.numel() for n, p in self.model.named_parameters() if not n.startswith("teach_")),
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
