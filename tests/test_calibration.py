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

    def test_choose_abstains_on_uncertain_rows(self):
        probs = [[0.95, 0.03, 0.02]] * 50 + [[0.4, 0.35, 0.25]] * 50
        gold = ["command.timer"] * 50 + ["none"] * 50
        threshold, margin, utility = choose(probs, gold, ACTIONS)
        self.assertGreater(threshold, 0.4)
        self.assertLessEqual(threshold, 0.95)
        self.assertTrue(math.isclose(utility, 1.0))


if __name__ == "__main__":
    unittest.main()
