# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Tests of the search pairs; skipped unless the training requirements are installed (requirements-train.txt)."""

import importlib.util
import random
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

    from veya_model.retrieval import Pairs, loss, mine


@unittest.skipUnless(HAS_TORCH, "training requirements not installed")
class RetrievalTest(unittest.TestCase):
    def test_each_passage_keeps_the_queries_closest_to_it(self):
        Q = torch.eye(4)
        P = torch.tensor([[0.0, 0.9, 0.1, 0.0], [0.0, 0.0, 0.2, 0.8]])
        self.assertEqual(mine(Q, P, k=2, chunk=1).tolist(), [[1, 2], [3, 2]])

    def test_a_draw_pairs_distinct_passages_with_their_own_queries(self):
        nearest = torch.tensor([[0, 1], [2, 3], [4, 5]])
        pairs = Pairs([str(i) for i in range(6)], ["a", "b", "c"], torch.zeros(6, 2), torch.zeros(3, 2), nearest)
        queries, passages = pairs.draw(3, random.Random(1))
        self.assertEqual(sorted(passages), [0, 1, 2])
        for q, p in zip(queries, passages):
            self.assertIn(q, nearest[p].tolist())

    def test_a_student_ranking_like_the_teacher_costs_less(self):
        torch.manual_seed(0)
        q, p = F.normalize(torch.randn(6, 8), dim=-1), F.normalize(torch.randn(6, 8), dim=-1)
        same = loss(q, p, q, p, 0.05, 0.05)
        other = loss(q, p.flip(0), q, p, 0.05, 0.05)
        self.assertAlmostEqual(same.item(), 0.0, places=5)
        self.assertGreater(other.item(), same.item())


if __name__ == "__main__":
    unittest.main()
