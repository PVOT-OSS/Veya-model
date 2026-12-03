# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Tests of the training code; skipped unless the training requirements are installed (requirements-train.txt)."""

import importlib.util
import random
import unittest

HAS_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "tokenizers"))

if HAS_TORCH:
    import torch

    from veya_model import encoder
    from veya_model.encoder import Config, DualEncoder, gelu
    from veya_model.train import Sampler, contrastive, schedule

TEXTS = ["set a timer for 10 minutes", "wake me up at 7", "call mum", "open the camera app"] * 5


@unittest.skipUnless(HAS_TORCH, "training requirements not installed")
class EncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.tok = encoder.train_tokenizer(TEXTS, vocab_size=200)
        cls.model = DualEncoder(Config(vocab=cls.tok.get_vocab_size(), dim=32, layers=1, heads=2, ff=64, tags=3))
        cls.model.eval()

    def test_encode_pads_truncates_and_keeps_sep(self):
        ids, mask, offsets = encoder.encode(self.tok, ["call mum", "set a timer for 10 minutes"], 5)
        self.assertEqual(ids.shape, (2, 5))
        self.assertEqual(mask[0].tolist(), [1, 1, 1, 1, 0])
        sep = self.tok.token_to_id(encoder.SEP)
        self.assertEqual(ids[1, -1].item(), sep)
        self.assertEqual(offsets[1][-1], (0, 0))
        padded, _, _ = encoder.encode(self.tok, ["call mum"], 64, pad_to_length=True)
        self.assertEqual(padded.shape, (1, 64))

    def test_embeddings_are_unit_length_and_padding_does_not_matter(self):
        short, smask, _ = encoder.encode(self.tok, ["call mum"], 64)
        long, lmask, _ = encoder.encode(self.tok, ["call mum"], 64, pad_to_length=True)
        with torch.no_grad():
            a, slots = self.model.request(short, smask)
            b, _ = self.model.request(long, lmask)
        self.assertEqual(a.shape, (1, 256))
        self.assertEqual(slots.shape, (1, short.shape[1], 3))
        self.assertAlmostEqual(a.norm().item(), 1.0, places=5)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_gelu_is_the_tanh_form(self):
        x = torch.linspace(-5, 5, 101)
        self.assertTrue(torch.allclose(gelu(x), torch.nn.functional.gelu(x, approximate="tanh"), atol=1e-6))


@unittest.skipUnless(HAS_TORCH, "training requirements not installed")
class LossTest(unittest.TestCase):
    def test_contrastive_prefers_the_right_cards(self):
        gold = torch.tensor([0, 0, 1, 3])  # column 3 is none
        target = torch.nn.functional.one_hot(gold, 4).float()
        right = torch.full((4, 4), -5.0)
        right[torch.arange(4), gold] = 5.0
        uniform = contrastive(torch.zeros(4, 4), target, 3).item()
        self.assertLess(contrastive(right, target, 3).item(), 0.2 * uniform)
        self.assertGreater(contrastive(-right, target, 3).item(), 5.0)

    def test_contrastive_takes_soft_targets(self):
        target = torch.tensor([[0.5, 0.5, 0.0]])
        even = contrastive(torch.tensor([[2.0, 2.0, -5.0]]), target, 2).item()
        lopsided = contrastive(torch.tensor([[4.0, 0.0, -5.0]]), target, 2).item()
        self.assertLess(even, lopsided)

    def test_the_request_model_says_whether_it_needs_the_writer(self):
        model = DualEncoder(Config(vocab=50, dim=16, layers=1, heads=2, ff=32, tags=3)).eval()
        ids = torch.ones(1, 6, dtype=torch.int32)
        out = encoder.RequestModel(model)(ids, torch.ones_like(ids))
        self.assertEqual((1, 1), tuple(out["needs_writer"].shape))
        self.assertTrue(0.0 <= float(out["needs_writer"]) <= 1.0)

    def test_schedule_warms_up_and_decays(self):
        self.assertAlmostEqual(schedule(0, 100, 10), 0.1)
        self.assertAlmostEqual(schedule(10, 100, 10), 1.0)
        self.assertAlmostEqual(schedule(100, 100, 10), 0.0)

    def test_sampler_flattens_counts(self):
        rows = ["a"] * 90 + ["b"] * 10
        drawn = Sampler(rows, lambda r: r, 0.0, random.Random(1)).draw(4000)
        self.assertAlmostEqual(drawn.count("b") / 4000, 0.5, delta=0.05)


if __name__ == "__main__":
    unittest.main()
