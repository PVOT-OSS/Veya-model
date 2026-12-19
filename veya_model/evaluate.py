# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Measures a trained dual encoder against the roadmap's gates (docs/roadmap.md) and writes `metrics.json`.

    .venv/bin/python -m veya_model.evaluate runs/p21

Candidates are always every card in `cards.json`, held-out ones included, as on the phone; `none` is a constant score
appended to every row of scores: the model's `none_score`, refitted on validation for top-1
(`calibration.fit_none_score`; the trained value and test top-1 at it are reported too). The temperature, abstain
threshold and clarify margin are fitted on validation only (`calibration.py`, with the validation requests where Veya asks), then applied to
the test splits. `--threshold` keeps a release's abstain threshold instead (the margin is still fitted at it): where
validation utility is flat the fitted threshold moves between seeds, and the app would act more or less often for no
reason. Reported:

- top-1 per split and source, over the cards and `none`; the three outcomes with their utility; ECE; selective
  accuracy; out-of-scope abstention (all `none` rows, and CLINC150's `oos` alone);
- held-out actions (test_unseen): top-1 among all cards (`none` left out, the roadmap's gate) and with `none`;
- hard negatives: how often the right card (or `none`) beats the look-alike, per kind and per confusable pair;
- asking: on the requests where Veya's rules ask, how often the model asks with the same choices, and how often
  it asks on clear requests;
- needs_writer: accuracy at 0.5 and ROC AUC on labelled test requests;
- slots: exact span F1 on Veya's test rows;
- forgetting: stage-1 test accuracy (public requests against their own intents' cards) after stage 1 and now;
- regression: the sentences of Veya's own tests (`tests/test_routing.py`). They are a training component, so the
  model alone must reproduce them all (rows of held-out actions are reported apart); the system number runs
  Veya's phrase rules first and the model only where they find nothing, as the app does.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch

from veya_model import calibration, encoder, search
from veya_model.calibration import NONE
from veya_model.cards import card, card_action
from veya_model.encoder import CARD_LENGTH, REQUEST_LENGTH
from veya_model.matcher import english
from veya_model.noise import Noise
from veya_model.pairs import (
    GENERATED,
    VALIDATION_UNSEEN,
    BroadCards,
    Data,
    WriterLabels,
    broad_pairs,
    label,
    routing,
    routing_engines,
    spans,
    tainted_labels,
    validation_unseen,
)
from veya_model.train import MIN_EXAMPLES, VEYA, _Pair

ROOT = Path(__file__).resolve().parent.parent


class Scorer:
    def __init__(self, run: Path, threads: int = 8):
        torch.set_num_threads(threads)
        self.model, self.tok, self.tags = encoder.load(run)
        self.none_score = self.model.none_score.item()

    @torch.no_grad()
    def requests(self, texts: Sequence[str], batch: int = 512):
        embs, tags, offsets, writer = [], [], [], []
        for i in range(0, len(texts), batch):
            ids, mask, offs = encoder.encode(self.tok, texts[i : i + batch], REQUEST_LENGTH)
            q, logits, w, _ = self.model.request_features(ids, mask)
            embs.append(q)
            writer += torch.sigmoid(w).tolist()
            for row, o in zip(logits.argmax(-1).tolist(), offs):
                tags.append([self.tags[t] for t in row])
                offsets.append(o)
        return torch.cat(embs), tags, offsets, writer

    @torch.no_grad()
    def cards(self, texts: Sequence[str], batch: int = 128) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch):
            ids, mask, _ = encoder.encode(self.tok, texts[i : i + batch], CARD_LENGTH)
            out.append(self.model.action(ids, mask))
        return torch.cat(out)

    def scores(self, q: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Cosines against the cards, then `none`'s constant score as the last column."""
        return torch.cat([q @ a.T, torch.full((len(q), 1), self.none_score)], 1)


def correction_pairs(embeddings, actions: Sequence[str], low: float = 0.8, chunk: int = 1024) -> dict:
    """Cosines at or above [low] between requests ([embeddings], unit rows of a torch tensor) for the same
    action and for different ones, with the pair counts. Pairs of two `none` requests are left out: nothing
    says whether reusing a correction between them would be right."""
    labels = list(actions)
    code = {a: i for i, a in enumerate(sorted(set(labels)))}
    ids = torch.tensor([code[a] for a in labels])
    real = torch.tensor([a != NONE for a in labels])
    same, different, n_same, n_different = [], [], 0, 0
    for start in range(0, len(labels), chunk):
        end = min(start + chunk, len(labels))
        cos = embeddings[start:end] @ embeddings.T
        rows = torch.arange(start, end).unsqueeze(1)
        upper = torch.arange(len(labels)).unsqueeze(0) > rows
        counted = upper & (real[start:end].unsqueeze(1) | real.unsqueeze(0))
        alike = (ids[start:end].unsqueeze(1) == ids.unsqueeze(0)) & counted
        unlike = counted & ~alike
        n_same += int(alike.sum())
        n_different += int(unlike.sum())
        close = cos >= low
        same += cos[alike & close].tolist()
        different += cos[unlike & close].tolist()
    return {"same": same, "different": different, "n_same": n_same, "n_different": n_different}


def pct(n: float, d: float) -> float:
    return round(100.0 * n / d, 2) if d else 0.0


def outcomes(probs, gold, actions, threshold, margin) -> dict:
    keys = Counter()
    for p, g in zip(probs, gold):
        keys[calibration.score(calibration.decide(p, actions, threshold, margin), g)] += 1
    n = len(gold)
    real = sum(1 for g in gold if g != NONE)
    none = n - real
    acted = keys["act_right"] + keys["act_wrong"] + keys["act_coin"]
    return {
        "rows": n,
        **{k: pct(v, n) for k, v in sorted(keys.items())},
        "none_abstained": pct(keys["abstain_none"], none) if none else None,
        "real_abstained": pct(keys["abstain_real"], real) if real else None,
        "precision_when_acting": pct(keys["act_right"], acted),
        "utility": round(sum(calibration.UTILITY[k] * v for k, v in keys.items()) / max(1, n), 4),
    }


def selective(conf: Sequence[float], correct: Sequence[bool], coverages=(1.0, 0.9, 0.8, 0.7, 0.5)) -> dict:
    order = sorted(range(len(conf)), key=lambda i: -conf[i])
    out = {}
    for c in coverages:
        k = max(1, int(round(c * len(order))))
        out[f"{int(c * 100)}%"] = pct(sum(correct[i] for i in order[:k]), k)
    return out


def slot_f1(rows: Sequence[dict], tags, offsets) -> dict:
    tp = fp = fn = 0
    for row, t, o in zip(rows, tags, offsets):
        gold = {(s["name"], s["value"]) for s in row["slots"]}
        found = set(spans(t, o, row["text"]).items())
        tp += len(gold & found)
        fp += len(found - gold)
        fn += len(gold - found)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"rows": len(rows), "precision": round(100 * p, 2), "recall": round(100 * r, 2),
            "f1": round(100 * 2 * p * r / (p + r), 2) if p + r else 0.0}


def auc(scores: Sequence[float], labels: Sequence[float]) -> float | None:
    """ROC AUC in percent (Mann-Whitney, ties averaged)."""
    pos = sum(1 for y in labels if y == 1.0)
    neg = sum(1 for y in labels if y == 0.0)
    if not pos or not neg:
        return None
    ranked = sorted(zip(scores, labels))
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        rank_sum += sum(1 for k in range(i, j) if ranked[k][1] == 1.0) * (i + j + 1) / 2
        i = j
    return round(100 * (rank_sum - pos * (pos + 1) / 2) / (pos * neg), 2)


def broad_accuracy(scorer: Scorer, data: Data, without: Sequence[str] = ()) -> dict:
    """Stage-1 task: public test requests against cards of their own data sets' intents (no `none`), [without]
    some labels."""
    tainted = tainted_labels(data.splits, data.held_out) | set(without)
    train = broad_pairs((r for r in data.splits["train"] if r["source"] != VEYA), excluded=tainted)
    sizes = Counter(p.action for p in train)
    cards = BroadCards(_Pair(p.text, p.action) for p in train if p.action != NONE and sizes[p.action] >= MIN_EXAMPLES)
    known = set(cards.actions)
    test = [p for p in broad_pairs((r for r in data.splits["test"] if r["source"] != VEYA), excluded=tainted)
            if p.action in known]
    a = scorer.cards([cards.card(x) for x in cards.actions])
    q = scorer.requests([p.text for p in test])[0]
    pred = (q @ a.T).argmax(1).tolist()
    right = sum(cards.actions[i] == p.action for i, p in zip(pred, test))
    return {"rows": len(test), "labels": len(cards.actions), "top1": pct(right, len(test))}


PHONE_CHECKS = ROOT / "data/checks/phone.toml"
# Other evaluation-only requests, reported the same way under their own key in metrics.json
CHECKS = {"smalltalk_checks": ROOT / "data/checks/smalltalk.toml", "slot_checks": ROOT / "data/checks/slots.toml"}


def phone_checks(scorer: Scorer, data: Data, a: torch.Tensor, temperature: float, threshold: float, margin: float,
                 path: Path = PHONE_CHECKS) -> list[dict]:
    """What the model does with the requests a phone run got wrong (`data/checks/phone.toml`, never trained on):
    the fitted policy's outcome, the top three cards and the slot spans."""
    import tomllib

    normalize = english().normalize
    out = []
    for check in tomllib.loads(path.read_text(encoding="utf-8"))["check"]:
        names = [c["action"] for c in data.cards]
        cards = a
        if "card" in check:
            c = check["card"]
            extra = card(c["action"], c["says"], [tuple(x) for x in c.get("slots", ())], c["examples"])
            names.append(extra.action)
            cards = torch.cat([a, scorer.cards([extra.text])])
        names.append(NONE)
        text = normalize(check["text"])
        q, tags, offsets, writer = scorer.requests([text])
        scores = scorer.scores(q, cards)
        probs = torch.softmax(scores / temperature, 1)[0]
        d = calibration.decide(probs.tolist(), names, threshold, margin)
        top = probs.topk(3)
        found = spans(tags[0], offsets[0], text)
        out.append({
            "text": check["text"], "expected": check["action"], "outcome": d.outcome,
            "action": d.action, "choices": list(getattr(d, "choices", ()) or ()),
            "right": d.outcome == calibration.ACT and d.action == check["action"],
            "top3": [[names[i], round(p, 3)] for p, i in zip(top.values.tolist(), top.indices.tolist())],
            "slots": found, "slots_expected": check.get("slots"),
            "needs_writer": round(writer[0], 3),
            "slots_right": None if "slots" not in check else all(found.get(k) == v for k, v in check["slots"].items()),
        })
    return out


def where_they_go(scores: torch.Tensor, gold: Sequence[str], actions: Sequence[str], held: set[str],
                  none_score: float) -> dict:
    """Held-out requests: their own card's cosine against the best seen card's and `none`'s, and which seen cards
    win and by how much (the phase 2.2 diagnosis)."""
    rows = torch.arange(len(gold))
    own = scores[rows, torch.tensor([actions.index(g) for g in gold])]
    seen = torch.tensor([a in held or a == NONE for a in actions])
    best_seen, winner = scores.masked_fill(seen, -1e9).max(1)
    lost = (best_seen > own).nonzero().squeeze(1).tolist()
    margin = (best_seen - own)[lost] if lost else torch.zeros(1)
    return {
        "own_cosine": round(own.mean().item(), 4), "best_seen_cosine": round(best_seen.mean().item(), 4),
        "own_above_none": pct(int((own > none_score).sum()), len(gold)),
        "lost_to_seen": pct(len(lost), len(gold)),
        "lost_margin_median": round(margin.median().item(), 4),
        "winners": dict(Counter(actions[winner[i]] for i in lost).most_common(8)),
    }


def _seen_cards_top1(scores: torch.Tensor, gold, rows, actions, held) -> dict:
    """Top-1 over the seen cards and `none`, held-out cards left out: on all rows and on the comparable ones."""
    pred = scores.masked_fill(torch.tensor([a in held for a in actions]), -1e9).argmax(1).tolist()
    ok = [actions[p] == g for p, g in zip(pred, gold)]
    comparable = [label(r.get("origin", "")) not in VALIDATION_UNSEEN for r in rows]
    return {"top1_seen_cards": pct(sum(ok), len(ok)),
            "top1_seen_cards_comparable": pct(sum(o for o, c in zip(ok, comparable) if c), sum(comparable))}


def _decisions(scores: torch.Tensor, temperature: float, actions, threshold, margin):
    probs = torch.softmax(scores / temperature, 1).tolist()
    return probs, [calibration.decide(p, actions, threshold, margin) for p in probs]


def evaluate(run: Path, data: Data, threads: int = 8, threshold: float | None = None) -> dict:
    scorer = Scorer(run, threads)
    actions = [*(c["action"] for c in data.cards), NONE]
    held = data.held_out
    index = {a: i for i, a in enumerate(actions)}
    a = scorer.cards([c["text"] for c in data.cards])
    writer_label = WriterLabels()

    def score(texts):
        q, tags, offs, writer = scorer.requests(list(texts))
        return scorer.scores(q, a), tags, offs, writer

    val = data.splits["validation"]
    val_amb = data.ambiguous.get("validation", [])
    val_scores = score([r["text"] for r in val])[0]
    # `none`'s score as trained sits where the batches' mix put it; validation has the real mix of requests
    trained_none = scorer.none_score
    scorer.none_score = calibration.fit_none_score(val_scores.tolist(), [index[r["action"]] for r in val], trained_none)
    val_scores[:, -1] = scorer.none_score
    temperature = calibration.fit_temperature(val_scores.tolist(), [index[r["action"]] for r in val])
    all_scores = torch.cat([val_scores, score([r["text"] for r in val_amb])[0]]) if val_amb else val_scores
    val_probs = torch.softmax(all_scores / temperature, 1).tolist()
    val_gold = [r["action"] for r in val] + [tuple(r["actions"]) for r in val_amb]
    thresholds = calibration.THRESHOLDS if threshold is None else (threshold,)
    threshold, margin, val_utility = calibration.choose(val_probs, val_gold, actions, thresholds)

    def recall_pairs(rows):
        unique = {r["text"]: r["action"] for r in rows}
        return correction_pairs(scorer.requests(list(unique))[0], list(unique.values()))

    val_pairs = recall_pairs(val)
    recall = calibration.fit_correction_recall(**val_pairs)
    test_pairs = recall_pairs(data.splits["test"])
    recall_test = calibration.fit_correction_recall(**test_pairs, low=recall["threshold"], high=recall["threshold"])

    result: dict = {
        "calibration": {"temperature": round(temperature, 5), "none_score": round(scorer.none_score, 5),
                        "none_score_trained": round(trained_none, 5),
                        "abstain_threshold": threshold, "clarify_margin": margin,
                        "validation_utility": round(val_utility, 4), "utility_weights": calibration.UTILITY,
                        "correction_recall": recall["threshold"]},
        "correction_recall": {"validation": recall, "test": recall_test,
                              "pairs": {"validation": [val_pairs["n_same"], val_pairs["n_different"]],
                                        "test": [test_pairs["n_same"], test_pairs["n_different"]]}},
        "splits": {},
    }
    none_column = torch.tensor([x == NONE for x in actions])
    for split in ("validation", "test", "test_unseen"):
        rows = data.splits[split]
        scores, tags, offs, writer = score([r["text"] for r in rows])
        probs_t = torch.softmax(scores / temperature, 1)
        probs = probs_t.tolist()
        pred = scores.argmax(1).tolist()
        pred_cards = scores.masked_fill(none_column, -1e9).argmax(1).tolist()
        gold = [r["action"] for r in rows]
        correct = [actions[p] == g for p, g in zip(pred, gold)]
        conf = probs_t.max(1).values.tolist()
        by_source, by_action = defaultdict(list), defaultdict(list)
        for r, ok in zip(rows, correct):
            by_source[r["source"]].append(ok)
            by_action[r["action"]].append(ok)
        real = [i for i, g in enumerate(gold) if g != NONE]
        oos = [i for i, r in enumerate(rows) if r.get("origin") == "clinc150:oos"]
        entry = {
            "rows": len(rows),
            "top1": pct(sum(correct), len(rows)),
            "top1_trained_none": pct(sum(actions[p] == g for p, g in zip(
                scores.clone().index_fill_(1, torch.tensor([len(actions) - 1]), trained_none).argmax(1).tolist(), gold)),
                len(rows)),
            # as phase 2.1 scored it in effect: its held-out cards were too weak to take anything (2 of 7,154 rows),
            # so here they leave the candidates; with the comparable rows, this is the like-for-like seen top-1
            **_seen_cards_top1(scores, gold, rows, actions, held),
            "top1_in_scope_cards_only": pct(sum(actions[pred_cards[i]] == gold[i] for i in real), len(real)),
            # without the public labels kept out of training for unseen validation (2.1 trained them as `none`)
            "top1_comparable": pct(sum(ok for ok, r in zip(correct, rows)
                                       if label(r.get("origin", "")) not in VALIDATION_UNSEEN),
                                   sum(1 for r in rows if label(r.get("origin", "")) not in VALIDATION_UNSEEN)),
            "none_abstained_top1": pct(sum(correct[i] for i, g in enumerate(gold) if g == NONE),
                                       sum(1 for g in gold if g == NONE)),
            "in_scope_top1": pct(sum(correct[i] for i in real), len(real)),
            "top1_by_source": {s: pct(sum(v), len(v)) for s, v in sorted(by_source.items())},
            "outcomes": outcomes(probs, gold, actions, threshold, margin),
            "ece": round(100 * calibration.ece(conf, correct), 2),
            "brier": round(calibration.brier(probs, [index[g] for g in gold]), 4),
            "reliability": calibration.reliability(conf, correct),
            "selective_top1": selective(conf, correct),
            "confident_errors": {
                "all": calibration.confident_errors(conf, correct),
                "in_scope": calibration.confident_errors([conf[i] for i in real], [correct[i] for i in real]),
                "out_of_scope": calibration.confident_errors(
                    [conf[i] for i, g in enumerate(gold) if g == NONE], [correct[i] for i, g in enumerate(gold) if g == NONE]),
            },
        }
        if oos:
            entry["clinc_oos"] = outcomes([probs[i] for i in oos], [gold[i] for i in oos], actions, threshold, margin)
        labelled = [(w, y) for w, r in zip(writer, rows) if (y := writer_label(r)) is not None]
        if labelled:
            entry["needs_writer"] = {
                "rows": len(labelled), "positives": sum(1 for _, y in labelled if y == 1.0),
                "accuracy_at_0.5": pct(sum((w >= 0.5) == (y == 1.0) for w, y in labelled), len(labelled)),
                "auc": auc([w for w, _ in labelled], [y for _, y in labelled]),
            }
        if split == "test_unseen":
            entry["top1_all_cards"] = pct(sum(actions[p] == g for p, g in zip(pred_cards, gold)), len(rows))
            entry["by_action"] = {}
            for act in sorted(by_action):
                idx = [i for i, g in enumerate(gold) if g == act]
                entry["by_action"][act] = {
                    "rows": len(idx),
                    "top1_all_cards": pct(sum(actions[pred_cards[i]] == act for i in idx), len(idx)),
                    "top1": pct(sum(by_action[act]), len(idx)),
                    "outcomes": outcomes([probs[i] for i in idx], [gold[i] for i in idx], actions, threshold, margin),
                }
            entry["by_source_all_cards"] = {
                s: pct(sum(actions[pred_cards[i]] == gold[i] for i, r in enumerate(rows) if r["source"] == s),
                       sum(1 for r in rows if r["source"] == s))
                for s in sorted({r["source"] for r in rows})
            }
            entry["predicted_instead"] = dict(
                Counter(actions[p] for p, g in zip(pred_cards, gold) if actions[p] != g).most_common(10))
            others = torch.tensor([x not in held for x in actions])
            only = scores.masked_fill(others, -1e9).argmax(1).tolist()
            entry["top1_held_out_cards_only"] = pct(sum(actions[p] == g for p, g in zip(only, gold)), len(rows))
            entry["where_they_go"] = where_they_go(scores, gold, actions, held, scorer.none_score)
        if split == "test":
            entry["top1_by_action"] = {k: [len(v), pct(sum(v), len(v))] for k, v in sorted(by_action.items())}
            slotted = [i for i, r in enumerate(rows) if r["source"] == VEYA and r["slots"]]
            entry["slots"] = slot_f1([rows[i] for i in slotted], [tags[i] for i in slotted], [offs[i] for i in slotted])
        result["splits"][split] = entry

    # Unseen actions on validation: public labels kept out of training, scored with all of Veya's cards
    unseen_cards, unseen_rows = validation_unseen(data.splits)
    if unseen_rows:
        names = [*(c["action"] for c in data.cards), *unseen_cards, NONE]
        b = scorer.cards(list(unseen_cards.values()))
        q = scorer.requests([r["text"] for r in unseen_rows])[0]
        sc = scorer.scores(q, torch.cat([a, b]))
        gold = [r["action"] for r in unseen_rows]
        pred = sc.argmax(1).tolist()
        pred_cards = sc[:, :-1].argmax(1).tolist()
        theirs = len(data.cards)
        own_only = (sc[:, theirs:-1].argmax(1) + theirs).tolist()
        result["validation_unseen"] = {
            "rows": len(unseen_rows), "labels": len(unseen_cards),
            "top1_all_cards": pct(sum(names[p] == g for p, g in zip(pred_cards, gold)), len(gold)),
            "top1_with_none": pct(sum(names[p] == g for p, g in zip(pred, gold)), len(gold)),
            "top1_unseen_cards_only": pct(sum(names[p] == g for p, g in zip(own_only, gold)), len(gold)),
            "by_label": {x: pct(sum(names[p] == x for p, g in zip(pred_cards, gold) if g == x), gold.count(x))
                         for x in unseen_cards},
            "predicted_instead": dict(Counter(names[p] for p, g in zip(pred_cards, gold) if names[p] != g).most_common(8)),
            "where_they_go": where_they_go(sc, gold, names, set(unseen_cards), scorer.none_score),
        }

    # Asking: where Veya's rules ask, and on clear requests
    test_amb = data.ambiguous.get("test", [])
    if test_amb:
        amb_probs, amb_dec = _decisions(score([r["text"] for r in test_amb])[0], temperature, actions, threshold, margin)
        test_rows = data.splits["test"]
        _, clear_dec = _decisions(score([r["text"] for r in test_rows])[0], temperature, actions, threshold, margin)
        real_dec = [d for d, r in zip(clear_dec, test_rows) if r["action"] != NONE]
        result["asking"] = {
            "ambiguous_rows": len(test_amb),
            "asked_with_veyas_choices": pct(sum(calibration.score(d, tuple(r["actions"])) == "ask_needed"
                                                for d, r in zip(amb_dec, test_amb)), len(test_amb)),
            "asked_at_all": pct(sum(d.outcome == calibration.ASK for d in amb_dec), len(test_amb)),
            "acted_on_one": pct(sum(d.outcome == calibration.ACT for d in amb_dec), len(test_amb)),
            "clear_rows": len(real_dec),
            "asked_when_clear": pct(sum(d.outcome == calibration.ASK for d in real_dec), len(real_dec)),
            "outcomes": outcomes(amb_probs, [tuple(r["actions"]) for r in test_amb], actions, threshold, margin),
        }

    # Typed noise on in-scope test requests (another seed than training's): still the action, never the writer
    noise, noise_rng = Noise(), random.Random("noisy-commands/evaluation")
    clean_rows = [r for r in data.splits["test"] if r["action"] != NONE]
    noisy = [(r, t) for r in clean_rows if (t := noise(r["text"], noise_rng)) != r["text"]]
    n_scores, _, _, n_writer = score([t for _, t in noisy])
    n_probs, n_dec = _decisions(n_scores, temperature, actions, threshold, margin)
    c_writer = score([r["text"] for r, _ in noisy])[3]
    n_gold = [r["action"] for r, _ in noisy]
    result["noisy_commands"] = {
        "rows": len(noisy), "examples": [t for _, t in noisy[:8]],
        "top1": pct(sum(actions[int(n_scores[i].argmax())] == g for i, g in enumerate(n_gold)), len(noisy)),
        "outcomes": outcomes(n_probs, n_gold, actions, threshold, margin),
        "needs_writer_at_0.5": pct(sum(w >= 0.5 for w in n_writer), len(noisy)),
        "needs_writer_at_0.5_clean": pct(sum(w >= 0.5 for w in c_writer), len(noisy)),
        "writer_and_abstained": pct(sum(w >= 0.5 and d.outcome == calibration.ABSTAIN
                                        for w, d in zip(n_writer, n_dec)), len(noisy)),
    }

    if PHONE_CHECKS.exists():
        result["phone_checks"] = phone_checks(scorer, data, a, temperature, threshold, margin)
    for key, path in CHECKS.items():
        if path.exists():
            result[key] = phone_checks(scorer, data, a, temperature, threshold, margin, path)
    if search.SEARCH_CHECKS.exists():
        result["search"] = search.model(scorer, search.load())

    result["hard_negatives"] = {}
    for split in ("test", "test_unseen"):
        negs = [n for n in data.negatives[split] if n["action"] in index]
        q = scorer.requests([n["text"] for n in negs])[0]
        slot_cards = sorted({n["card"] for n in negs if n["kind"] == "slot_kind"})
        extra = scorer.cards(slot_cards) if slot_cards else a[:0]
        extra_index = {c: i for i, c in enumerate(slot_cards)}
        by_kind, by_pair = defaultdict(list), defaultdict(list)
        for i, n in enumerate(negs):
            right = scorer.none_score if n["action"] == NONE else float(q[i] @ a[index[n["action"]]])
            wrong_vec = extra[extra_index[n["card"]]] if n["kind"] == "slot_kind" else a[index[n["negative"]]]
            ok = right > float(q[i] @ wrong_vec)
            by_kind[n["kind"]].append(ok)
            if n["kind"] == "confusable":
                by_pair[f"{n['action']} vs {n['negative']}"].append(ok)
        result["hard_negatives"][split] = {
            "by_kind": {k: [len(v), pct(sum(v), len(v))] for k, v in sorted(by_kind.items())},
            "worst_pairs": {k: [len(v), pct(sum(v), len(v))]
                            for k, v in sorted(by_pair.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[:8]
                            if len(v) >= 5},
        }

    # Regression: the sentences Veya's own tests route
    routed = routing(english().normalize)
    engines = {group: english(**options) for group, options in routing_engines().items()}
    probs, decisions = _decisions(score([r["text"] for r in routed])[0], temperature, actions, threshold, margin)
    seen_rows = [i for i, r in enumerate(routed) if r["action"] not in held]
    misses, system_misses = [], []
    for i in seen_rows:
        r = routed[i]
        model = actions[max(range(len(actions)), key=lambda k: probs[i][k])]
        if model != r["action"]:
            misses.append({"text": r["text"], "expected": r["action"], "model": model, "test": r["origin"]})
        found = engines[r["engine"]].resolve(r["raw"], veto=r["veto"] or None)  # as Veya's own test routes it
        if found.kind == "ambiguous":
            system = "ask"
        elif found.intent:
            system = card_action(found.intent)
        else:
            d = decisions[i]
            system = d.action if d.outcome == calibration.ACT else NONE
        if system != r["action"]:
            system_misses.append({"text": r["text"], "expected": r["action"], "system": system, "test": r["origin"]})
    held_rows = [i for i, r in enumerate(routed) if r["action"] in held]
    result["regression"] = {
        "rows": len(seen_rows),
        "model_top1": pct(len(seen_rows) - len(misses), len(seen_rows)), "misses": misses,
        "system_top1": pct(len(seen_rows) - len(system_misses), len(seen_rows)), "system_misses": system_misses,
        "held_out_rows": len(held_rows),
        "held_out_model_top1": pct(
            sum(actions[max(range(len(actions)), key=lambda k: probs[i][k])] == routed[i]["action"] for i in held_rows),
            len(held_rows)),
    }

    result["forgetting"] = {"final": broad_accuracy(scorer, data)}
    baseline = run / "stage1"
    if not (baseline / "model.pt").exists() and (run / "train.json").exists():
        init = json.loads((run / "train.json").read_text(encoding="utf-8")).get("init")
        baseline = Path(init) if init else baseline
    if (baseline / "model.pt").exists():
        result["forgetting"]["after_stage1"] = broad_accuracy(Scorer(baseline, threads), data)
        result["forgetting"]["drop_points"] = round(
            result["forgetting"]["after_stage1"]["top1"] - result["forgetting"]["final"]["top1"], 2)
        # Stage 1 never trains the validation-unseen labels; a run that trains them (--validation-unseen 0) would
        # gain on them and hide what it forgets elsewhere, so the drop is also given without them.
        final = broad_accuracy(scorer, data, VALIDATION_UNSEEN)["top1"]
        before = broad_accuracy(Scorer(baseline, threads), data, VALIDATION_UNSEEN)["top1"]
        result["forgetting"]["drop_points_without_validation_unseen"] = round(before - final, 2)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=GENERATED)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--threshold", type=float, help="keep this abstain threshold instead of fitting one")
    args = parser.parse_args(argv)
    result = evaluate(args.run, Data.load(args.data), args.threads, args.threshold)
    (args.run / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["calibration"]))
    for split, entry in result["splits"].items():
        print(split, entry["top1"], {k: entry.get(k) for k in ("top1_all_cards", "needs_writer", "ece", "brier")},
              entry["outcomes"])
        print(split, "confident errors", json.dumps(entry["confident_errors"]))
    if "validation_unseen" in result:
        v = result["validation_unseen"]
        print("validation_unseen", v["top1_all_cards"], v["top1_with_none"], v["top1_unseen_cards_only"])
    u = result["splits"]["test_unseen"]
    print("test_unseen all cards", u["top1_all_cards"], "with none", u["top1"], json.dumps(u["where_they_go"]))
    print("asking", json.dumps(result.get("asking", {})))
    nc = result["noisy_commands"]
    print("noisy", nc["rows"], "top1", nc["top1"], "writer", nc["needs_writer_at_0.5"], "clean", nc["needs_writer_at_0.5_clean"],
          "writer+abstain", nc["writer_and_abstained"])
    for c in result.get("phone_checks", []) + [c for key in CHECKS for c in result.get(key, [])]:
        print("phone", c["text"], "->", c["outcome"], c["action"], c["top3"], c["slots"], c["slots_right"])
    if "search" in result:
        print("search", json.dumps({k: v for k, v in result["search"].items() if k != "misses"}))
    print("hard negatives", json.dumps({k: v["by_kind"] for k, v in result["hard_negatives"].items()}))
    reg = result["regression"]
    print("regression model", reg["model_top1"], len(reg["misses"]), "misses; system", reg["system_top1"])
    print("forgetting", json.dumps(result["forgetting"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
