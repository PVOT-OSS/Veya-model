# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import math
import random
import unittest

from veya_model.calibration import (
    ABSTAIN,
    ACT,
    ASK,
    choose,
    decide,
    ece,
    fit_correction_recall,
    fit_none_score,
    fit_temperature,
    nll,
    score,
    softmax,
)

ACTIONS = ["command.timer", "command.alarm", "none"]


class SoftmaxTest(unittest.TestCase):
    def test_sums_to_one_and_orders(self):
        p = softmax([0.9, 0.5, 0.1], 0.1)
        self.assertAlmostEqual(sum(p), 1.0)
        self.assertGreater(p[0], p[1])
        self.assertGreater(p[1], p[2])


class TemperatureTest(unittest.TestCase):
    def test_recovers_the_temperature_that_made_the_labels(self):
        rng = random.Random(5)
        rows, gold = [], []
        for _ in range(3000):
            scores = [rng.uniform(-1, 1) for _ in range(4)]
            p = softmax(scores, 0.2)
            rows.append(scores)
            gold.append(rng.choices(range(4), weights=p)[0])
        t = fit_temperature(rows, gold)
        self.assertAlmostEqual(t, 0.2, delta=0.03)
        self.assertLessEqual(nll(rows, gold, t), nll(rows, gold, 0.05))


class NoneScoreTest(unittest.TestCase):
    def test_moves_to_where_most_rows_are_right(self):
        # two cards and none (last column); none trained at 0.40, but out-of-scope rows score 0.42 on a card
        rows = [[0.42, 0.1, 0.40], [0.43, 0.2, 0.40], [0.60, 0.1, 0.40], [0.1, 0.55, 0.40]]
        gold = [2, 2, 0, 1]
        fitted = fit_none_score(rows, gold, 0.40)
        self.assertGreaterEqual(fitted, 0.43)
        self.assertLess(fitted, 0.55)

    def test_keeps_the_trained_score_when_nothing_is_gained(self):
        rows = [[0.6, 0.1, 0.4], [0.1, 0.2, 0.4]]
        self.assertEqual(fit_none_score(rows, [0, 2], 0.4), 0.4)


class EceTest(unittest.TestCase):
    def test_perfect_and_overconfident(self):
        self.assertEqual(ece([1.0, 1.0, 0.0], [True, True, False]), 0.0)
        self.assertAlmostEqual(ece([0.9] * 10, [True] * 5 + [False] * 5), 0.4)


class DecideTest(unittest.TestCase):
    def test_three_outcomes(self):
        self.assertEqual(decide([0.9, 0.05, 0.05], ACTIONS, 0.5, 0.1).outcome, ACT)
        self.assertEqual(decide([0.9, 0.05, 0.05], ACTIONS, 0.5, 0.1).action, "command.timer")
        self.assertEqual(decide([0.4, 0.3, 0.3], ACTIONS, 0.5, 0.1).outcome, ABSTAIN)
        self.assertEqual(decide([0.1, 0.1, 0.8], ACTIONS, 0.5, 0.1).outcome, ABSTAIN)  # none wins
        asked = decide([0.5, 0.45, 0.05], ACTIONS, 0.3, 0.1)
        self.assertEqual((asked.outcome, asked.choices), (ASK, ("command.timer", "command.alarm")))
        # two cards that tie ask even when neither alone reaches the threshold, if together they do
        tie = decide([0.48, 0.47, 0.05], ACTIONS, 0.75, 0.05)
        self.assertEqual((tie.outcome, tie.choices), (ASK, ("command.timer", "command.alarm")))
        self.assertEqual(decide([0.35, 0.33, 0.32], ACTIONS, 0.75, 0.05).outcome, ABSTAIN)  # together too unsure
        # a close second that is `none` is not offered as a choice
        self.assertEqual(decide([0.5, 0.0, 0.5 - 1e-6], ACTIONS, 0.3, 0.1).outcome, ACT)

    def test_score(self):
        self.assertEqual(score(decide([0.9, 0.05, 0.05], ACTIONS, 0.5, 0.0), "command.timer"), "act_right")
        self.assertEqual(score(decide([0.9, 0.05, 0.05], ACTIONS, 0.5, 0.0), "none"), "act_wrong")
        self.assertEqual(score(decide([0.2, 0.2, 0.6], ACTIONS, 0.5, 0.0), "none"), "abstain_none")
        self.assertEqual(score(decide([0.2, 0.2, 0.6], ACTIONS, 0.5, 0.0), "command.alarm"), "abstain_real")
        self.assertEqual(score(decide([0.5, 0.45, 0.05], ACTIONS, 0.3, 0.1), "command.alarm"), "ask_right")

    def test_where_veya_asks_asking_is_right_and_acting_a_coin_flip(self):
        both = ("command.alarm", "command.timer")
        close = decide([0.48, 0.47, 0.05], ACTIONS, 0.3, 0.1)
        self.assertEqual("ask_needed", score(close, both))
        self.assertEqual("act_coin", score(decide([0.9, 0.05, 0.05], ACTIONS, 0.5, 0.0), both))
        self.assertEqual("abstain_real", score(decide([0.2, 0.2, 0.6], ACTIONS, 0.5, 0.0), both))

    def test_choose_fits_a_margin_when_veya_asks(self):
        probs = [[0.9, 0.08, 0.02]] * 50 + [[0.5, 0.46, 0.04]] * 10
        gold = ["command.timer"] * 50 + [("command.alarm", "command.timer")] * 10
        _, margin, _ = choose(probs, gold, ACTIONS)
        self.assertGreater(margin, 0.04)
        self.assertLess(margin, 0.82)

    def test_choose_takes_the_smallest_margin_that_does_as_well(self):
        # ties at a gap of 0.04: margins 0.05 to 0.3 ask on them alike; 0.2 and 0.3 also ask on one clear row in
        # three thousand that they get right by asking instead of wrong by acting, a gain under the tolerance
        probs = [[0.9, 0.08, 0.02]] * 3000 + [[0.48, 0.44, 0.08]] * 20 + [[0.55, 0.38, 0.07]]
        gold = ["command.timer"] * 3000 + [("command.alarm", "command.timer")] * 20 + ["command.alarm"]
        _, margin, _ = choose(probs, gold, ACTIONS)
        self.assertEqual(0.05, margin)

    def test_choose_abstains_on_uncertain_rows(self):
        probs = [[0.95, 0.03, 0.02]] * 50 + [[0.4, 0.35, 0.25]] * 50
        gold = ["command.timer"] * 50 + ["none"] * 50
        threshold, margin, utility = choose(probs, gold, ACTIONS)
        self.assertGreater(threshold, 0.4)
        self.assertLessEqual(threshold, 0.95)
        self.assertTrue(math.isclose(utility, 1.0))

    def test_choose_keeps_a_given_threshold_and_fits_the_margin_at_it(self):
        probs = [[0.95, 0.03, 0.02]] * 50 + [[0.4, 0.35, 0.25]] * 50 + [[0.5, 0.46, 0.04]] * 10
        gold = ["command.timer"] * 50 + ["none"] * 50 + [("command.alarm", "command.timer")] * 10
        fitted, _, _ = choose(probs, gold, ACTIONS)
        threshold, margin, utility = choose(probs, gold, ACTIONS, (0.3,))
        self.assertNotEqual(0.3, fitted)
        self.assertEqual(0.3, threshold)
        self.assertGreater(margin, 0.04)
        self.assertLess(utility, choose(probs, gold, ACTIONS)[2])


if __name__ == "__main__":
    unittest.main()


class ProperScoresTest(unittest.TestCase):
    def test_brier_is_zero_when_sure_and_right_and_two_when_sure_and_wrong(self):
        from veya_model.calibration import brier

        self.assertEqual(brier([[1.0, 0.0]], [0]), 0.0)
        self.assertEqual(brier([[1.0, 0.0]], [1]), 2.0)
        self.assertAlmostEqual(brier([[0.5, 0.5]], [0]), 0.5)

    def test_reliability_bins_count_every_row(self):
        from veya_model.calibration import reliability

        table = reliability([0.05, 0.95, 1.0, 0.55], [False, True, True, False])
        self.assertEqual(sum(b["rows"] for b in table), 4)
        top = table[-1]
        self.assertEqual((top["rows"], top["observed"]), (2, 1.0))

    def test_confident_errors_counts_only_sure_predictions(self):
        from veya_model.calibration import confident_errors

        out = confident_errors([0.95, 0.99, 0.5, 0.91], [True, False, False, False])
        self.assertEqual((out["confident"], out["wrong"]), (3, 2))
        self.assertAlmostEqual(out["share_wrong"], 66.67)


class OrderTest(unittest.TestCase):
    def test_permuting_the_cards_never_changes_the_verdict(self):
        """Scores are per card (a dot product) and the softmax and decision read them as a set: the order in
        which cards are given cannot change the outcome or the action (docs/contract.md)."""
        rng = random.Random(11)
        for _ in range(500):
            n = rng.randint(2, 12)
            actions = [f"a.{i}" for i in range(n)] + ["none"]
            scores = [rng.uniform(-0.2, 0.9) for _ in range(n)] + [rng.uniform(0.2, 0.6)]
            if rng.random() < 0.3:  # ties between cards too
                scores[1] = scores[0]
            t, threshold, margin = rng.choice([0.02, 0.05, 0.1]), rng.choice([0.0, 0.5, 0.75]), rng.choice([0.0, 0.1, 0.3])
            base = decide(softmax(scores, t), actions, threshold, margin)
            order = list(range(n + 1))
            rng.shuffle(order)
            moved = decide(softmax([scores[i] for i in order], t), [actions[i] for i in order], threshold, margin)
            self.assertEqual(base.outcome, moved.outcome)
            if base.outcome == ACT:
                self.assertEqual(base.action, moved.action)
            self.assertEqual(set(base.choices), set(moved.choices))


class CorrectionRecallTest(unittest.TestCase):
    def test_the_threshold_keeps_wrong_recalls_under_the_rate(self):
        different = [0.81, 0.86, 0.905, 0.95]  # the close ones of 10,000 pairs, of which one may be recalled
        same = [0.82, 0.9, 0.93, 0.97, 0.99]
        got = fit_correction_recall(same, different, n_same=10, n_different=10_000, rate=1e-4)
        self.assertEqual(0.91, got["threshold"])
        self.assertEqual(1 / 10_000, got["different_recalled"])
        self.assertEqual(0.3, got["same_recalled"])

    def test_nothing_close_takes_the_lowest_threshold(self):
        got = fit_correction_recall([0.9], [], n_same=1, n_different=100, low=0.8)
        self.assertEqual(0.8, got["threshold"])
        self.assertEqual(1.0, got["same_recalled"])
