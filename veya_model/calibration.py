# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Turning scores into Veya's three outcomes, and measuring how honest the probabilities are (standard
library only, so the app's rules can be checked without the training stack).

Per request the model gives one cosine score per candidate card, and `none` gets the model's constant
`none_score` (`none` is no card: it wins when no card beats that score). With the temperature `T` from
`labels.json`, `p = softmax(scores / T)` over the cards and `none`. Then (docs/contract.md):

- **abstain** when `none` wins;
- **ask** when the best two cards are within the clarify margin and together reach the abstain threshold (two
  actions that tie share the probability, so neither alone can reach a threshold above one half);
- **abstain** when the best probability is below the abstain threshold;
- **act** on the best action otherwise.

A request's right answer is an action, `none`, or (where Veya's own rules ask) a tuple of the actions Veya
offers: asking with them is right, acting on one of them is a coin flip.

`fit_none_score` moves `none`'s score to where validation's top-1 is best; `fit_temperature` picks `T` by
negative log-likelihood on validation; `choose` picks the threshold and margin
on validation by the utility below; `ece` is the expected calibration error of the top probability;
`fit_correction_recall` picks how close two requests' embeddings must be for Veya to reuse a correction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

NONE = "none"
ACT, ASK, ABSTAIN = "act", "ask", "abstain"

# Utility of each outcome (per request), used to pick the threshold and margin. Acting wrongly is the worst
# outcome for an assistant that controls the phone; asking costs the user a tap; abstaining on a real request
# costs a retry.
UTILITY = {
    "act_right": 1.0,
    "act_wrong": -2.0,
    "ask_right": 0.5,  # the right action is one of the two choices
    "ask_wrong": -0.5,
    "abstain_none": 1.0,  # nothing to do, nothing done
    "abstain_real": -0.25,
    # where Veya's rules ask between actions (gold is a tuple)
    "ask_needed": 1.0,  # offered the same choices
    "ask_partly": 0.25,  # one of them among the choices
    "act_coin": -0.5,  # acted on one of them: right or wrong by chance, (1 - 2) / 2
}


def softmax(scores: Sequence[float], temperature: float) -> list[float]:
    top = max(scores)
    exps = [math.exp((s - top) / temperature) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def nll(rows: Sequence[Sequence[float]], gold: Sequence[int], temperature: float) -> float:
    total = 0.0
    for scores, g in zip(rows, gold):
        top = max(scores)
        log_z = math.log(sum(math.exp((s - top) / temperature) for s in scores))
        total -= (scores[g] - top) / temperature - log_z
    return total / max(1, len(rows))


def fit_temperature(rows: Sequence[Sequence[float]], gold: Sequence[int], low=0.005, high=1.0, steps=60) -> float:
    """The temperature with the lowest NLL, by golden-section search on log T."""
    a, b = math.log(low), math.log(high)
    ratio = (math.sqrt(5) - 1) / 2
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = nll(rows, gold, math.exp(c)), nll(rows, gold, math.exp(d))
    for _ in range(steps):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = nll(rows, gold, math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = nll(rows, gold, math.exp(d))
    return math.exp((a + b) / 2)


NONE_SHIFTS = tuple(round(0.005 * i, 3) for i in range(-20, 21))


def fit_none_score(rows: Sequence[Sequence[float]], gold: Sequence[int], none_score: float,
                   shifts: Sequence[float] = NONE_SHIFTS) -> float:
    """`none`'s score (the last column of every row, [none_score] as trained) that gets the most rows' top-1
    right, among [none_score] + each shift; ties keep the smallest shift. The trained constant is where the
    batches' mix put the boundary between "a card" and "nothing to do"; validation has the real mix."""
    best, best_right = none_score, -1
    for shift in sorted(shifts, key=abs):
        score = none_score + shift
        right = 0
        for row, g in zip(rows, gold):
            cards = row[:-1]
            top = max(range(len(cards)), key=cards.__getitem__)
            pick = len(row) - 1 if score >= cards[top] else top  # `none` wins a tie, as in `decide`
            right += pick == g
        if right > best_right:
            best, best_right = score, right
    return best


# A user keeps a handful of corrections and every request is checked against all of them, so a pair rate of
# 1e-4 recalls a wrong one for about one request in a thousand with ten corrections kept.
CORRECTION_RATE = 1e-4


def fit_correction_recall(same: Sequence[float], different: Sequence[float], n_same: int, n_different: int,
                          rate: float = CORRECTION_RATE, low: float = 0.8, high: float = 0.995,
                          step: float = 0.005) -> dict:
    """The smallest cosine on a grid from [low] to [high] at or above which at most [rate] of the [n_different]
    pairs of requests for different actions fall ([different] need only hold those at or above [low]), and the
    share of the [n_same] pairs for the same action it recalls ([same]: those at or above [low])."""
    steps = round((high - low) / step)
    for k in range(steps + 1):
        t = round(low + k * step, 4)
        wrong = sum(c >= t for c in different)
        if wrong <= rate * n_different or k == steps:
            return {"threshold": t, "different_recalled": wrong / n_different if n_different else 0.0,
                    "same_recalled": sum(c >= t for c in same) / n_same if n_same else 0.0}
    raise AssertionError("unreachable")


def ece(confidence: Sequence[float], correct: Sequence[bool], bins: int = 15) -> float:
    """Expected calibration error with equal-width bins over [0, 1]."""
    count = [0] * bins
    conf = [0.0] * bins
    acc = [0.0] * bins
    for c, ok in zip(confidence, correct):
        b = min(bins - 1, int(c * bins))
        count[b] += 1
        conf[b] += c
        acc[b] += 1.0 if ok else 0.0
    n = max(1, len(confidence))
    return sum(abs(acc[b] - conf[b]) for b in range(bins) if count[b]) / n


def brier(probs: Sequence[Sequence[float]], gold: Sequence[int]) -> float:
    """Multi-class Brier score: mean over rows of the squared distance between the probabilities and the
    one-hot right answer (0 is perfect, 2 the worst)."""
    total = 0.0
    for p, g in zip(probs, gold):
        total += sum((x - (1.0 if i == g else 0.0)) ** 2 for i, x in enumerate(p))
    return total / max(1, len(gold))


def reliability(confidence: Sequence[float], correct: Sequence[bool], bins: int = 10) -> list[dict]:
    """Per equal-width bin of the top probability: rows, mean predicted probability, observed accuracy."""
    out = []
    for b in range(bins):
        low, high = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidence) if low <= c < high or (b == bins - 1 and c == 1.0)]
        if idx:
            out.append({"bin": f"{low:.1f}-{high:.1f}", "rows": len(idx),
                        "mean_predicted": round(sum(confidence[i] for i in idx) / len(idx), 4),
                        "observed": round(sum(1 for i in idx if correct[i]) / len(idx), 4)})
    return out


def confident_errors(confidence: Sequence[float], correct: Sequence[bool], at: float = 0.9) -> dict:
    """Of the predictions with top probability >= [at], how many are wrong."""
    sure = [ok for c, ok in zip(confidence, correct) if c >= at]
    wrong = sum(1 for ok in sure if not ok)
    return {"confident": len(sure), "wrong": wrong,
            "share_wrong": round(100.0 * wrong / len(sure), 2) if sure else 0.0,
            "share_of_rows": round(100.0 * wrong / len(confidence), 2) if confidence else 0.0}


@dataclass(frozen=True)
class Decision:
    outcome: str  # act | ask | abstain
    action: str | None  # the action acted on, or None
    choices: tuple[str, ...] = ()  # the two actions offered when asking


def decide(probs: Sequence[float], actions: Sequence[str], threshold: float, margin: float) -> Decision:
    # Ties never depend on the order the cards came in: `none` wins a tie, and two cards that tie are asked about.
    order = sorted(range(len(probs)), key=lambda i: (-probs[i], actions[i] != NONE, actions[i]))
    best = order[0]
    if actions[best] == NONE:
        return Decision(ABSTAIN, None)
    if len(order) > 1:
        second = order[1]
        gap = probs[best] - probs[second]
        if ((gap < margin or gap == 0.0) and actions[second] != NONE
                and probs[best] + probs[second] >= threshold):
            return Decision(ASK, None, (actions[best], actions[second]))
    if probs[best] < threshold:
        return Decision(ABSTAIN, None)
    return Decision(ACT, actions[best])


def score(decision: Decision, gold: str | tuple[str, ...]) -> str:
    """The utility key for [decision] when the right answer is [gold] (an action, `none`, or the actions Veya
    would offer as choices)."""
    if isinstance(gold, tuple):
        if decision.outcome == ABSTAIN:
            return "abstain_real"
        if decision.outcome == ASK:
            shared = len(set(decision.choices) & set(gold))
            return "ask_needed" if shared >= 2 else "ask_partly" if shared else "ask_wrong"
        return "act_coin" if decision.action in gold else "act_wrong"
    if decision.outcome == ABSTAIN:
        return "abstain_none" if gold == NONE else "abstain_real"
    if decision.outcome == ASK:
        return "ask_right" if gold in decision.choices else "ask_wrong"
    return "act_right" if decision.action == gold else "act_wrong"


def utility(
    probs: Sequence[Sequence[float]], gold: Sequence, actions: Sequence[str], threshold: float, margin: float
) -> float:
    total = 0.0
    for p, g in zip(probs, gold):
        total += UTILITY[score(decide(p, actions, threshold, margin), g)]
    return total / max(1, len(gold))


THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(0, 20))
MARGINS = (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)
MARGIN_TOLERANCE = 0.001  # utility per request: a tenth of a right action


def choose(
    probs: Sequence[Sequence[float]],
    gold: Sequence,
    actions: Sequence[str],
    thresholds: Sequence[float] = THRESHOLDS,
    margins: Sequence[float] = MARGINS,
) -> tuple[float, float, float]:
    """(threshold, margin, utility): the smallest margin whose best utility is within [MARGIN_TOLERANCE] of the best
    overall, then the best utility at it; ties keep the lower threshold. A wider margin asks on more clear requests
    for a gain of a few requests in ten thousand, which the validation set cannot tell from noise."""
    grid = [(t, m, utility(probs, gold, actions, t, m)) for t in thresholds for m in margins]
    top = max(u for _, _, u in grid)
    margin = min(m for _, m, u in grid if u >= top - MARGIN_TOLERANCE - 1e-12)
    best = (thresholds[0], margin, -math.inf)
    for t, m, u in grid:
        if m == margin and u > best[2] + 1e-12:
            best = (t, m, u)
    return best
