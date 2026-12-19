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

Options measured in phase 2.2 (docs/results/2026-12-phase-2.2.md): the teacher reads a card as the requests that
mean it (`--teacher-cards queries`), request–request similarities follow the teacher's (`--rkd-weight`, with words
from the teacher's vocabulary: `--rkd-words`), and Veya batches may carry typed-noise copies (`--noise-rows`), near
misses (`--negative-rows`) and cards of public labels Veya has no action for (`--public-cards`). The public labels
in `pairs.VALIDATION_UNSEEN` never train (`--validation-unseen 1`), so unseen actions can be validated.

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
from veya_model.noise import Noise, fillers
from veya_model.pairs import (
    GENERATED,
    VALIDATION_UNSEEN,
    BroadCards,
    BroadPool,
    CardPool,
    Data,
    WriterLabels,
    bio,
    bio_tags,
    broad_pairs,
    label,
    routing,
    tainted_labels,
    teacher_view,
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
    ambiguous_weight: float = 0.0  # ... their scores for the actions Veya offers kept equal (squared gap of logits)
    ambiguous_kd: int = 1  # 0: the teacher, which always prefers one of them, does not distil those requests
    ambiguous_noise: int = 0  # 1: typed-noise copies of those requests join them (still ambiguous)
    noise_rows: int = 0  # stage 3: typed-noise copies of Veya's requests in every Veya batch (noise.py)
    noise_fillers: int = 0  # 1: the noise may also drop a filler word in ("pls timer 10 min"; noise.toml [filler])
    negative_rows: int = 0  # stage 3: near-miss and excluded-word requests in every Veya batch
    public_cards: int = 0  # stage 3: cards of public labels Veya has no action for, beside Veya's in every batch
    public_rows: int = 0  # ... and requests of those labels; Veya's `none` rows of a present label target its card
    teacher: str = "multilingual-e5-small"  # "" to train without distillation
    validation_unseen: int = 1  # 1: keep pairs.VALIDATION_UNSEEN's public labels out of all training
    teacher_cards: str = "queries"  # how the teacher reads a card: "queries" (pairs.teacher_view) or "passage"
    rkd_weight: float = 0.0  # request–request similarities follow the teacher's (relational distillation)
    rkd_words: int = 0  # ... with this many words of the tokenizer's vocabulary beside every batch's requests
    rkd_vocabulary: str = "teacher"  # words from: "teacher" (whole words of its tokenizer) or "student"
    rkd_temperature: float = 0.05  # the student's; the teacher's is kd_temperature
    rkd_sets: str = ""  # phase 2.3: words and phrases from phrases.SETS ("words,wordnet,dialogue") instead of rkd_vocabulary
    rkd_cap: int = 0  # ... at most this many per set (0: all)
    phrases_from: str = ""  # leave out of the phrases the evaluation requests of this data directory, not --data's
    # (a run trained on an all-actions build but evaluated on the protocol's: the same phrases as its stage 1, whose
    # teacher embeddings are then cached)
    tokenizer_phrases: str = ""  # stage 1 from scratch: also train the tokenizer on these phrase sets
    scope: int = 0  # 1: the embedding's last dimension is a learned in-scope score (encoder.DualEncoder)
    scope_weight: float = 0.0  # ... also trained directly: in scope (a card is the target) or not, in Veya batches
    scope_broad: int = 0  # 1: in stage-1 batches the in-scope score learns "Veya has an action for this", not the batch's ranking
    view_weight: float = 0.0  # a card's embedding follows the mean of its own examples read as requests (detached)
    view_cards: int = 8  # ... for this many of a step's cards
    card_drop: float = 0.0  # stage 3: share of seen cards no row of the batch targets, dropped from its candidates
    minimal_pairs: float = 0.0  # stage 3: share of Veya rows joined by a near-identical request of another action
    search_pairs: int = 0  # passages, each with one of its queries, beside every step's batch (retrieval.py)
    search_weight: float = 0.0  # ... their query-passage scores follow the teacher's (search by meaning)
    search_cap: int = 100000  # ... drawn from at most this many passages
    kd_weight: float = 0.5
    kd_agree: int = 0  # 1: distil only requests whose own card the teacher ranks first, so its errors are not taught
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


def relational(student: torch.Tensor, teacher: torch.Tensor, t_student: float, t_teacher: float) -> torch.Tensor:
    """KL from the teacher's to the student's distribution over the other rows, per row: the student's requests
    keep the teacher's neighbours ("respond to sam" next to "reply to sam"), in the space that is scored."""
    eye = torch.eye(len(student), dtype=torch.bool)
    s = (student @ student.T / t_student).masked_fill(eye, -1e9)
    t = (F.normalize(teacher, dim=-1) @ F.normalize(teacher, dim=-1).T / t_teacher).masked_fill(eye, -1e9)
    return F.kl_div(torch.log_softmax(s, 1), torch.softmax(t, 1), reduction="batchmean")


def _fingerprint(texts: Sequence[str], kind: str, name: str) -> str:
    h = hashlib.sha256(f"{name}/{kind}".encode())
    for t in texts:
        h.update(t.encode("utf-8") + b"\0")
    return h.hexdigest()[:24]


def teacher_embeddings(name: str, texts: Sequence[str], kind: str, threads: int) -> torch.Tensor:
    """The teacher's embeddings of [texts], cached by content in data/cache/teacher-embeddings/. Several teachers
    ("a,b"): each one's unit embeddings side by side, scaled so that a dot product is the mean of their cosines."""
    import numpy as np

    if "," in name:
        parts = [teacher_embeddings(n, texts, kind, threads) for n in name.split(",")]
        return torch.cat(parts, 1) / math.sqrt(len(parts))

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


def minimal_pairs(actions: dict[str, str], most: int = 2) -> dict[str, list[str]]:
    """Templates of another action within [most] word edits of each template ("call {subject}" and "call
    {number}"; "open {app}" and "open {setting} settings"): minimal pairs, near-identical requests whose right
    action differs."""
    words = {t: t.split() for t in actions}
    by_length = defaultdict(list)
    for t, w in words.items():
        by_length[len(w)].append(t)

    def distance(a: list[str], b: list[str]) -> int:
        row = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            prev, row[0] = row[0], i
            for j, y in enumerate(b, 1):
                prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
        return row[-1]

    out: dict[str, list[str]] = {}
    for t, w in words.items():
        def close(u: str) -> bool:  # one word apart, or two in a long template, sharing a literal word
            d = distance(w, words[u])
            shared = {x for x in w if not x.startswith("{")} & set(words[u])
            return bool(shared) and (d == 1 or (d <= most and min(len(w), len(words[u])) >= 5))

        near = [u for n in range(len(w) - most, len(w) + most + 1) for u in by_length.get(n, ())
                if actions[u] != actions[t] and close(u)]
        if near:
            out[t] = sorted(near)
    return out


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
        self.unseen_labels = set(VALIDATION_UNSEEN) if s.validation_unseen else set()
        train = [r for r in train if label(r.get("origin", "")) not in self.unseen_labels]
        pairs = broad_pairs((r for r in train if r["source"] != VEYA), excluded=tainted | self.unseen_labels)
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
        noise, noise_rng = Noise(filler=fillers() if s.noise_fillers else None), random.Random(f"{s.seed}/noise")
        self.noisy = []
        for r in self.veya_rows:
            if r["action"] != NONE and (text := noise(r["text"], noise_rng)) != r["text"]:
                self.noisy.append({"text": text, "action": r["action"], "slots": None, "writer": 0.0})
        self.ambiguous = [r for r in data.ambiguous.get("train", []) if set(r["actions"]) <= set(self.card_actions)]
        if s.ambiguous_noise:
            amb_rng = random.Random(f"{s.seed}/ambiguous-noise")
            self.ambiguous += [{**r, "text": t} for r in list(self.ambiguous) for _ in range(2)
                               if (t := noise(r["text"], amb_rng)) != r["text"]]
        self.negatives = [n for n in data.negatives["train"] if n["action"] in allowed]
        self.misses = [{**n, "writer": 0.0 if n["action"] != NONE else None} for n in self.negatives
                       if n["kind"] in ("near_miss", "excluded")]
        # Public labels Veya has no action for: their requests are `none` to Veya's cards, but have a card of their own
        mapped = {label(r.get("origin", "")) for r in train if r["source"] != VEYA and r["action"] != NONE}
        self.public = [a for a in self.broad_cards.actions if a not in mapped]
        self.public_set = set(self.public)
        self.public_rows = defaultdict(list)
        for r in self.broad:
            if r["action"] in self.public:
                self.public_rows[r["action"]].append(r)
        self.pool = CardPool(self.seen, templates(train), s.seed)
        self.by_template = defaultdict(list)
        for r in self.veya_rows:
            if r.get("template") and r["action"] != NONE:
                self.by_template[r["template"]].append(r)
        self.minimal = minimal_pairs({t: rs[0]["action"] for t, rs in self.by_template.items()})

        names = sorted({slot["name"] for c in data.cards for slot in c["slots"]}
                       | {x["name"] for r in train for x in (r.get("slots") or ())})
        self.tags = bio_tags(names)

        self.teacher = None
        if s.teacher:
            request_texts = sorted({r["text"] for r in [*self.broad, *self.veya_rows, *self.routing, *self.negatives,
                                                         *self.noisy]}
                                   | {r["text"] for r in self.ambiguous})
            card_texts = sorted(set(self.pool.texts()) | set(self.broad_pool.texts())
                                | {n["card"] for n in self.negatives if n["kind"] == "slot_kind"})
            self.teacher = {
                "request": dict(zip(request_texts, range(len(request_texts)))),
                "card": dict(zip(card_texts, range(len(card_texts)))),
                "R": teacher_embeddings(s.teacher, request_texts, "request", max(8, s.threads)),
                "C": self._teacher_cards(card_texts),
            }

        self.init = init
        width = int(self.teacher["R"].shape[1]) if self.teacher else 0
        if init is not None:  # continue from a saved model (e.g. another run's stage1/), with its tokenizer
            self.model, self.tok, tags = encoder.load(init)
            if tags != self.tags:
                raise ValueError(f"{init} was trained with other slot tags")
            config = self.model.config
            if config.teacher != width or config.scope != s.scope:
                # new distillation heads (never shipped) or the in-scope dimension: the rest carries over
                state = {k: v for k, v in self.model.state_dict().items()
                         if not (config.teacher != width and k.startswith("teach_"))}
                config.teacher, config.scope = width, s.scope
                self.model = DualEncoder(config)
                self.model.load_state_dict(state, strict=False)
        else:
            corpus = [r["text"] for r in train] + [r["text"] for r in self.routing] + self.pool.texts()
            corpus += self.broad_pool.texts()
            if s.tokenizer_phrases:  # words of the distillation phrases get pieces of their own
                from veya_model import phrases

                exclude = phrases.evaluated(self._evaluated_splits(data))
                corpus += phrases.build(s.tokenizer_phrases.split(","), exclude,
                                        s.teacher.split(",")[0] or "multilingual-e5-small", s.rkd_cap, s.seed)
            self.tok = encoder.train_tokenizer(corpus, s.vocab)
            config = Config(vocab=self.tok.get_vocab_size(), dim=s.dim, layers=s.layers, heads=s.heads, ff=s.ff,
                            tags=len(self.tags), teacher=width, scope=s.scope)
            self.model = DualEncoder(config)
        self.words: list[str] = []
        if self.teacher is not None and s.rkd_weight and s.rkd_words:
            if s.rkd_sets:
                from veya_model import phrases

                first = s.teacher.split(",")[0]
                exclude = phrases.evaluated(self._evaluated_splits(data))
                self.words = phrases.build(s.rkd_sets.split(","), exclude, first, s.rkd_cap, s.seed)
            elif s.rkd_vocabulary == "teacher":
                from veya_model.teacher import words as teacher_words

                self.words = teacher_words(s.teacher.split(",")[0])
            else:
                self.words = sorted(w for w in self.tok.get_vocab() if len(w) >= 3 and w.isalpha())
            self.teacher["word"] = {w: i for i, w in enumerate(self.words)}
            self.teacher["W"] = teacher_embeddings(s.teacher, self.words, "request", max(8, s.threads))
        self.search = None
        if self.teacher is not None and s.search_pairs:
            from veya_model import phrases, retrieval, search

            checks = search.load()
            exclude = phrases.evaluated(self._evaluated_splits(data)) | retrieval.checked(
                [*checks.items.values(), *(text for text, _ in checks.queries)])
            self.search = retrieval.build(exclude, s.teacher, s.search_cap, s.seed,
                                          lambda texts, kind: teacher_embeddings(s.teacher, texts, kind, max(8, s.threads)))
        self.log: dict = {"settings": asdict(self.s), "init": str(init) if init else None, "stages": {}}

    def _evaluated_splits(self, data: Data):
        return Data.load(Path(self.s.phrases_from)).splits if self.s.phrases_from else data.splits

    def _teacher_cards(self, card_texts: Sequence[str]) -> torch.Tensor:
        s = self.s
        if s.teacher_cards == "passage":
            return teacher_embeddings(s.teacher, card_texts, "card", max(8, s.threads))
        if s.teacher_cards != "queries":
            raise ValueError(f"unknown teacher_cards {s.teacher_cards!r}")
        views = [teacher_view(t) for t in card_texts]
        queries = sorted({q for v in views for q in v})
        at = {q: i for i, q in enumerate(queries)}
        Q = teacher_embeddings(s.teacher, queries, "request", max(8, s.threads))
        C = torch.stack([Q[[at[q] for q in v]].mean(0) for v in views])
        return F.normalize(C, dim=-1)

    # --- one contrastive step ------------------------------------------------------------------

    def _step(self, rows: Sequence[dict], card_texts: Sequence[str], targets: Sequence,
              scope_targets: Sequence[float] | None = None) -> tuple[torch.Tensor, dict]:
        """rows' requests against [card_texts] + `none`. A target is a card index, NONE or {index: weight}.
        With [scope_targets] the in-scope score is not moved by this batch's ranking (it is detached from the
        scores) but trained on these targets instead."""
        n_cards = len(card_texts)
        ids, mask, offsets = encoder.encode(self.tok, [r["text"] for r in rows], REQUEST_LENGTH)
        tags = torch.full(ids.shape, -100, dtype=torch.long)
        for i, (offs, row) in enumerate(zip(offsets, rows)):
            if row.get("slots") is not None:
                tags[i] = torch.tensor(bio(offs, row["slots"], self.tags))
        req = self.model.request_parts(ids, mask)
        q, slot_logits, writer_logit, q_pooled = req["embedding"], req["slot_logits"], req["writer_logit"], req["pooled"]
        if scope_targets is not None and req["scope_logit"] is not None:
            q = self.model._with_scope(req["semantic"], torch.tanh(req["scope_logit"]).detach())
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
        shared = [(i, list(t)) for i, t in enumerate(targets) if isinstance(t, dict) and len(t) > 1]
        if self.s.ambiguous_weight and shared:  # where Veya asks, neither action may pull ahead of the other
            gaps = [((logits[i, js] - logits[i, js].mean()) ** 2).mean() for i, js in shared]
            close = torch.stack(gaps).mean()
            parts["ambiguous"] = close.item()
            total = total + self.s.ambiguous_weight * close

        if self.s.view_weight:
            view = self._card_view(card_texts, a)
            parts["view"] = view.item()
            total = total + self.s.view_weight * view

        if self.s.scope_weight and req["scope_logit"] is not None and (self._scope_supervised or scope_targets):
            inside = (target[:, n_cards] < 0.5).float() if scope_targets is None else torch.tensor(scope_targets)
            scope = F.binary_cross_entropy_with_logits(req["scope_logit"], inside)
            parts["scope"] = scope.item()
            total = total + self.s.scope_weight * scope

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
            if self.s.rkd_weight:
                student, teacher = req["semantic"], tr  # the semantic part: scope is not the teacher's business
                if self.words:
                    words = self.rng.sample(self.words, min(self.s.rkd_words, len(self.words)))
                    wids, wmask, _ = encoder.encode(self.tok, words, REQUEST_LENGTH)
                    student = torch.cat([student, self.model.request_parts(wids, wmask)["semantic"]])
                    teacher = torch.cat([tr, self.teacher["W"][[self.teacher["word"][w] for w in words]]])
                rkd = relational(student, teacher, self.s.rkd_temperature, self.s.kd_temperature)
                parts["rkd"] = rkd.item()
                total = total + self.s.rkd_weight * rkd
            if self.search is not None and self.s.search_weight:
                found = self._search()
                parts["search"] = found.item()
                total = total + self.s.search_weight * found
            distil = target[:, n_cards] < 0.5
            if not self.s.ambiguous_kd:
                distil &= target.max(1).values > 0.999
            real = distil.nonzero().squeeze(1)
            if len(real) and self.s.kd_weight:
                teacher_p = torch.softmax((tr[real] @ tc.T) / self.s.kd_temperature, 1)
                if self.s.kd_agree:
                    agree = teacher_p.argmax(1) == target[real, :n_cards].argmax(1)
                    real, teacher_p = real[agree], teacher_p[agree]
            if len(real) and self.s.kd_weight:
                kd = F.kl_div(torch.log_softmax(logits[real, :n_cards], 1), teacher_p, reduction="batchmean")
                parts["kd"] = kd.item()
                total = total + self.s.kd_weight * kd
        return total, parts

    _scope_supervised = False

    def _search(self) -> torch.Tensor:
        from veya_model import retrieval

        pairs = self.search
        qi, pi = pairs.draw(self.s.search_pairs, self.rng)
        qids, qmask, _ = encoder.encode(self.tok, [pairs.queries[i] for i in qi], REQUEST_LENGTH)
        pids, pmask, _ = encoder.encode(self.tok, [pairs.passages[i] for i in pi], CARD_LENGTH)
        a = self.model.action(pids, pmask)
        items = F.normalize(a[:, :-1], dim=-1) if self.model.config.scope else a
        return retrieval.loss(self.model.request_parts(qids, qmask)["semantic"], items, pairs.Q[qi], pairs.P[pi],
                              self.s.rkd_temperature, self.s.kd_temperature)

    def _card_view(self, card_texts: Sequence[str], a: torch.Tensor) -> torch.Tensor:
        """1 - cosine between a card's semantic embedding and the mean of the student's own request embeddings
        of its `says` and examples (`pairs.teacher_view`, slots filled), the target detached: the action
        encoder learns to put a card where the requests it lists land, so a new card's place follows its
        examples."""
        chosen = self.rng.sample(range(len(card_texts)), min(self.s.view_cards, len(card_texts)))
        views = [teacher_view(card_texts[i]) for i in chosen]
        flat = [q for v in views for q in v]
        with torch.no_grad():
            ids, mask, _ = encoder.encode(self.tok, flat, REQUEST_LENGTH)
            e = self.model.request_parts(ids, mask)["semantic"]
        targets, at = [], 0
        for v in views:
            targets.append(F.normalize(e[at : at + len(v)].mean(0), dim=-1))
            at += len(v)
        semantic = F.normalize(a[chosen, :-1], dim=-1) if self.model.config.scope else a[chosen]
        return (1 - (semantic * torch.stack(targets)).sum(-1)).mean()

    def broad_step(self):
        self._scope_supervised = False  # a public label's request is in scope among its own data set's cards
        rows = self.broad_sampler.draw(self.s.batch)
        labels = list(dict.fromkeys(r["action"] for r in rows if r["action"] != NONE))
        others = [a for a in self.broad_cards.actions if a not in labels]
        labels += self.rng.sample(others, max(0, min(len(others), self.s.broad_candidates - len(labels))))
        avoid = {r["text"] for r in rows}
        card_texts = [self.broad_pool.pick(a, self.rng, avoid) for a in labels]
        index = {a: i for i, a in enumerate(labels)}
        scope_targets = None
        if self.s.scope_broad and self.model.config.scope:  # in scope means: Veya has an action for it
            scope_targets = [0.0 if r["action"] == NONE or r["action"] in self.public_set else 1.0 for r in rows]
        return self._step(rows, card_texts, [NONE if r["action"] == NONE else index[r["action"]] for r in rows],
                          scope_targets)

    def hard_step(self, rows: list[dict], negatives: list[dict]):
        self._scope_supervised = True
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
        self._scope_supervised = True
        left_out = {a for a in self.card_actions if self.rng.random() < s.leave_out}
        rows = list(rows)
        if s.minimal_pairs and self.minimal:
            for r in list(rows):
                if self.rng.random() < s.minimal_pairs and (partners := self.minimal.get(r.get("template"))):
                    rows.append(self.rng.choice(self.by_template[self.rng.choice(partners)]))
        rows += self.rng.sample(self.routing, min(s.routing_rows, len(self.routing)))
        if s.noise_rows and self.noisy:
            rows += self.rng.sample(self.noisy, min(s.noise_rows, len(self.noisy)))
        if s.negative_rows and self.misses:
            rows += self.rng.sample(self.misses, min(s.negative_rows, len(self.misses)))
        asked = self.rng.sample(self.ambiguous, min(s.ambiguous_rows, len(self.ambiguous)))
        if s.card_drop:  # vary which siblings compete: drop cards no row of this batch targets
            wanted = {r["action"] for r in rows} | {a for r in asked for a in r["actions"]}
            left_out |= {a for a in self.card_actions if a not in wanted and self.rng.random() < s.card_drop}
        present = [a for a in self.card_actions if a not in left_out]
        self.rng.shuffle(present)  # order is irrelevant to the loss; shuffled so nothing can come to rely on it
        card_texts = [self.pool.pick(a, self.rng, s.card_real, s.card_synthetic) for a in present]
        index = {a: i for i, a in enumerate(present)}
        targets: list = [index.get(r["action"], NONE) for r in rows]
        if s.public_cards and self.public:
            chosen = self.rng.sample(self.public, min(s.public_cards, len(self.public)))
            extra = []
            for a in chosen if s.public_rows else ():  # public_rows 0: the cards are distractors only
                pool = self.public_rows[a]
                extra += self.rng.sample(pool, min(len(pool), max(1, s.public_rows // len(chosen))))
            rows += extra
            targets += [NONE] * len(extra)
            avoid = {r["text"] for r in rows}
            for a in chosen:
                index[a] = len(card_texts)
                card_texts.append(self.broad_pool.pick(a, self.rng, avoid))
            for i, r in enumerate(rows):  # Veya's `none` rows of a label whose card is here: that card
                if targets[i] == NONE and (name := label(r.get("origin", ""))) in index:
                    targets[i] = index[name]
                elif targets[i] == NONE and r.get("action") in index:
                    targets[i] = index[r["action"]]
        for r in asked:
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
                "labels_excluded_validation_unseen": sorted(self.unseen_labels),
                "veya_pairs": len(self.veya_rows),
                "routing_rows": len(self.routing),
                "ambiguous_rows": len(self.ambiguous),
                "hard_negatives": len(self.negatives),
                "hard_negative_kinds": dict(Counter(n["kind"] for n in self.negatives)),
                "seen_cards": len(self.card_actions),
                "card_pool": len(self.pool.texts()),
                "public_labels_without_action": len(self.public),
                "stage3_negative_rows": len(self.misses),
                "noisy_rows": len(self.noisy),
                "minimal_pair_templates": len(self.minimal),
                "phrases": len(self.words) if self.s.rkd_sets else 0,
                "search_queries": len(self.search.queries) if self.search else 0,
                "search_passages": len(self.search.passages) if self.search else 0,
                "writer_labels": dict(Counter(str(r.get("writer")) for r in self.veya_rows)),
                "tags": len(self.tags),
                "rkd_words": len(self.words),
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
