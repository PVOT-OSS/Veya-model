# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Measures a trained dual encoder against the roadmap's gates (docs/roadmap.md) and writes `metrics.json`.

    .venv/bin/python -m veya_model.evaluate runs/proto

Candidates are always every card in `cards.json`, held-out ones included, as on the phone. The temperature,
abstain threshold and clarify margin are fitted on validation only (`calibration.py`) and then applied to the
test splits. Reported:

- top-1 accuracy per split and source; the three outcomes (act/ask/abstain) with their utility; ECE;
  selective accuracy; out-of-scope abstention (all `none` rows, and CLINC150's `oos` alone);
- held-out actions (test_unseen): top-1 and outcomes per action, from their cards alone;
- hard negatives: how often the right card beats the look-alike card, per kind and per confusable pair;
- slots: exact span F1 on Veya's test rows;
- forgetting: stage-1 test accuracy (public requests against their own data sets' intent cards) after
  stage 1 and after stage 3;
- regression: the sentences Veya's own tests route (`tests/test_routing.py`), against what those tests expect.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch

from veya_model import calibration, encoder
from veya_model.calibration import NONE
from veya_model.encoder import CARD_LENGTH, REQUEST_LENGTH
from veya_model.matcher import english
from veya_model.pairs import GENERATED, BroadCards, Data, broad_pairs, spans, tainted_labels
from veya_model.train import MIN_EXAMPLES, VEYA

ROOT = Path(__file__).resolve().parent.parent


class Scorer:
    def __init__(self, run: Path, threads: int = 8):
        torch.set_num_threads(threads)
        self.model, self.tok, self.tags = encoder.load(run)

    @torch.no_grad()
    def requests(self, texts: Sequence[str], batch: int = 512):
        embs, tags, offsets = [], [], []
        for i in range(0, len(texts), batch):
            ids, mask, offs = encoder.encode(self.tok, texts[i : i + batch], REQUEST_LENGTH)
            q, logits = self.model.request(ids, mask)
            embs.append(q)
            for row, o in zip(logits.argmax(-1).tolist(), offs):
                tags.append([self.tags[t] for t in row])
                offsets.append(o)
        return torch.cat(embs), tags, offsets

    @torch.no_grad()
    def cards(self, texts: Sequence[str], batch: int = 128) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch):
            ids, mask, _ = encoder.encode(self.tok, texts[i : i + batch], CARD_LENGTH)
            out.append(self.model.action(ids, mask))
        return torch.cat(out)


def pct(n: float, d: float) -> float:
    return round(100.0 * n / d, 2) if d else 0.0


def outcomes(probs, gold, actions, threshold, margin) -> dict:
    keys = Counter()
    for p, g in zip(probs, gold):
        keys[calibration.score(calibration.decide(p, actions, threshold, margin), g)] += 1
    n = len(gold)
    real = sum(1 for g in gold if g != NONE)
    none = n - real
    return {
        "rows": n,
        "act_right": pct(keys["act_right"], n),
        "act_wrong": pct(keys["act_wrong"], n),
        "ask_right": pct(keys["ask_right"], n),
        "ask_wrong": pct(keys["ask_wrong"], n),
        "abstain": pct(keys["abstain_none"] + keys["abstain_real"], n),
        "none_abstained": pct(keys["abstain_none"], none) if none else None,
        "real_abstained": pct(keys["abstain_real"], real) if real else None,
        "precision_when_acting": pct(keys["act_right"], keys["act_right"] + keys["act_wrong"]),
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


def broad_accuracy(scorer: Scorer, data: Data) -> dict:
    """Stage-1 task: public test requests against cards of their own data sets' intents."""
    tainted = tainted_labels(data.splits, data.held_out)
    train = broad_pairs((r for r in data.splits["train"] if r["source"] != VEYA), excluded=tainted)
    sizes = Counter(p.action for p in train)
    cards = BroadCards(p for p in train if p.action != NONE and sizes[p.action] >= MIN_EXAMPLES)
    known = set(cards.actions)
    test = [p for p in broad_pairs((r for r in data.splits["test"] if r["source"] != VEYA), excluded=tainted)
            if p.action in known]
    a = scorer.cards([cards.card(x) for x in cards.actions])
    q, _, _ = scorer.requests([p.text for p in test])
    pred = (q @ a.T).argmax(1).tolist()
    right = sum(cards.actions[i] == p.action for i, p in zip(pred, test))
    return {"rows": len(test), "labels": len(cards.actions), "top1": pct(right, len(test))}


def routing_rows() -> list[tuple[str, str, str]]:
    sys.path.insert(0, str(ROOT))
    from tests.test_routing import ROWS  # Veya's own tests' sentences and expectations

    out = []
    for _, rows in ROWS.values():
        for row in rows:
            out.append((row.text, row.intent or NONE, row.source))
    return out


def evaluate(run: Path, data: Data, threads: int = 8) -> dict:
    scorer = Scorer(run, threads)
    actions = [c["action"] for c in data.cards]
    held = data.held_out
    index = {a: i for i, a in enumerate(actions)}
    a = scorer.cards([c["text"] for c in data.cards])

    def score(rows):
        q, tags, offs = scorer.requests([r["text"] for r in rows])
        return (q @ a.T), tags, offs

    val = data.splits["validation"]
    val_scores, _, _ = score(val)
    val_gold = [index[r["action"]] for r in val]
    temperature = calibration.fit_temperature(val_scores.tolist(), val_gold)
    val_probs = torch.softmax(val_scores / temperature, 1).tolist()
    threshold, margin, val_utility = calibration.choose(val_probs, [r["action"] for r in val], actions)

    result: dict = {
        "calibration": {"temperature": round(temperature, 5), "abstain_threshold": threshold,
                        "clarify_margin": margin, "validation_utility": round(val_utility, 4),
                        "utility_weights": calibration.UTILITY},
        "splits": {},
    }
    for split in ("validation", "test", "test_unseen"):
        rows = data.splits[split]
        scores, tags, offs = score(rows)
        probs_t = torch.softmax(scores / temperature, 1)
        probs = probs_t.tolist()
        pred = scores.argmax(1).tolist()
        gold = [r["action"] for r in rows]
        correct = [actions[p] == g for p, g in zip(pred, gold)]
        conf = probs_t.max(1).values.tolist()
        by_source = defaultdict(list)
        by_action = defaultdict(list)
        for r, ok in zip(rows, correct):
            by_source[r["source"]].append(ok)
            by_action[r["action"]].append(ok)
        real = [ok for ok, g in zip(correct, gold) if g != NONE]
        oos = [i for i, r in enumerate(rows) if r.get("origin") == "clinc150:oos"]
        entry = {
            "rows": len(rows),
            "top1": pct(sum(correct), len(rows)),
            "top1_in_scope": pct(sum(real), len(real)),
            "top1_by_source": {s: pct(sum(v), len(v)) for s, v in sorted(by_source.items())},
            "outcomes": outcomes(probs, gold, actions, threshold, margin),
            "ece": round(100 * calibration.ece(conf, correct), 2),
            "selective_top1": selective(conf, correct),
        }
        if oos:
            entry["clinc_oos"] = outcomes([probs[i] for i in oos], [gold[i] for i in oos], actions, threshold, margin)
        if split == "test_unseen":
            entry["by_action"] = {}
            for act in sorted(by_action):
                idx = [i for i, g in enumerate(gold) if g == act]
                entry["by_action"][act] = {
                    "rows": len(idx), "top1": pct(sum(by_action[act]), len(idx)),
                    "outcomes": outcomes([probs[i] for i in idx], [gold[i] for i in idx], actions, threshold, margin),
                }
            confused = Counter(actions[p] for p, g in zip(pred, gold) if actions[p] != g)
            entry["predicted_instead"] = dict(confused.most_common(10))
        if split == "test":
            entry["top1_by_action"] = {k: [len(v), pct(sum(v), len(v))] for k, v in sorted(by_action.items())}
            slotted = [i for i, r in enumerate(rows) if r["source"] == VEYA and r["slots"]]
            entry["slots"] = slot_f1([rows[i] for i in slotted], [tags[i] for i in slotted], [offs[i] for i in slotted])
            entry["seen_only_top1"] = _seen_only(scores, rows, actions, held)
        result["splits"][split] = entry

    result["hard_negatives"] = {}
    for split in ("test", "test_unseen"):
        negs = [n for n in data.negatives[split] if n["action"] in index]
        q, _, _ = scorer.requests([n["text"] for n in negs])
        slot_cards = sorted({n["card"] for n in negs if n["kind"] == "slot_kind"})
        extra = scorer.cards(slot_cards) if slot_cards else a[:0]
        extra_index = {c: i for i, c in enumerate(slot_cards)}
        by_kind = defaultdict(list)
        by_pair = defaultdict(list)
        for i, n in enumerate(negs):
            right = float(q[i] @ a[index[n["action"]]])
            wrong_vec = extra[extra_index[n["card"]]] if n["kind"] == "slot_kind" else a[index[n["negative"]]]
            ok = right > float(q[i] @ wrong_vec)
            by_kind[n["kind"]].append(ok)
            if n["kind"] == "confusable":
                by_pair[f"{n['action']} vs {n['negative']}"].append(ok)
        result["hard_negatives"][split] = {
            "by_kind": {k: [len(v), pct(sum(v), len(v))] for k, v in sorted(by_kind.items())},
            "largest_pairs": {k: [len(v), pct(sum(v), len(v))]
                              for k, v in sorted(by_pair.items(), key=lambda kv: -len(kv[1]))[:12]},
            "worst_pairs": {k: [len(v), pct(sum(v), len(v))]
                            for k, v in sorted(by_pair.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[:8]
                            if len(v) >= 5},
        }

    # Regression: the sentences Veya's own tests route
    normalize = english().normalize
    routed = routing_rows()
    q, _, _ = scorer.requests([normalize(t) for t, _, _ in routed])
    scores = q @ a.T
    probs = torch.softmax(scores / temperature, 1).tolist()
    pred = scores.argmax(1).tolist()
    misses = []
    right = 0
    for (text, gold, source), p in zip(routed, pred):
        if actions[p] == gold:
            right += 1
        else:
            misses.append({"text": text, "expected": gold, "model": actions[p], "test": source})
    result["regression"] = {
        "rows": len(routed), "top1": pct(right, len(routed)),
        "outcomes": outcomes(probs, [g for _, g, _ in routed], actions, threshold, margin),
        "held_out_rows": sum(1 for _, g, _ in routed if g in held),
        "misses": misses,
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
    return result


def _seen_only(scores: torch.Tensor, rows, actions, held) -> float:
    """Top-1 on test when the held-out cards are not among the candidates (the training-time view)."""
    mask = torch.tensor([a in held for a in actions])
    pred = scores.masked_fill(mask, -1e9).argmax(1).tolist()
    return pct(sum(actions[p] == r["action"] for p, r in zip(pred, rows)), len(rows))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=GENERATED)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    result = evaluate(args.run, Data.load(args.data), args.threads)
    (args.run / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    brief = {k: v for k, v in result.items() if k not in ("splits", "hard_negatives", "regression")}
    print(json.dumps(brief, indent=2))
    for split, entry in result["splits"].items():
        print(split, entry["top1"], entry["outcomes"])
    print("hard negatives", json.dumps({k: v["by_kind"] for k, v in result["hard_negatives"].items()}))
    print("regression", result["regression"]["top1"], len(result["regression"]["misses"]), "misses")
    return 0


if __name__ == "__main__":
    sys.exit(main())
