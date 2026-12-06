# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Tests of the training code; skipped unless the training requirements are installed (requirements-train.txt)."""

import importlib.util
import random
import unittest

HAS_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "tokenizers"))

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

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


@unittest.skipUnless(HAS_TORCH, "training requirements not installed")
class ScopeTest(unittest.TestCase):
    """The in-scope dimension (phase 2.3) keeps the contract: unit embeddings, dot-product scores, and the same
    card first as the semantic part alone."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1)
        cls.tok = encoder.train_tokenizer(TEXTS, vocab_size=200)
        cls.model = DualEncoder(Config(vocab=cls.tok.get_vocab_size(), dim=32, layers=1, heads=2, ff=64, tags=3,
                                       embedding=16, scope=1))
        with torch.no_grad():
            torch.nn.init.normal_(cls.model.scope_head.weight)
        cls.model.eval()

    def test_unit_length_and_cards_share_the_last_dimension(self):
        ids, mask, _ = encoder.encode(self.tok, TEXTS[:4], 32)
        with torch.no_grad():
            parts = self.model.request_parts(ids, mask)
            cards = self.model.action(ids, mask)
        self.assertEqual(parts["embedding"].shape, (4, 16))
        self.assertTrue(torch.allclose(parts["embedding"].norm(dim=-1), torch.ones(4), atol=1e-5))
        self.assertTrue(torch.allclose(cards.norm(dim=-1), torch.ones(4), atol=1e-5))
        self.assertTrue(torch.allclose(cards[:, -1], cards[0, -1].expand(4)))
        self.assertTrue(torch.allclose(parts["embedding"][:, -1], torch.tanh(parts["scope_logit"])))

    def test_scope_moves_every_card_score_together_and_keeps_the_ranking(self):
        ids, mask, _ = encoder.encode(self.tok, TEXTS[:4], 32)
        with torch.no_grad():
            parts = self.model.request_parts(ids, mask)
            cards = self.model.action(ids, mask)
        scores = parts["embedding"] @ cards.T
        semantic = parts["semantic"] @ F.normalize(cards[:, :-1], dim=-1).T
        self.assertEqual(scores.argmax(1).tolist(), semantic.argmax(1).tolist())
        s, c = parts["embedding"][:, -1:], cards[0, -1]
        expected = torch.sqrt(1 - s * s) * torch.sqrt(1 - c * c) * semantic + s * c
        self.assertTrue(torch.allclose(scores, expected, atol=1e-5))


@unittest.skipUnless(HAS_TORCH, "training requirements not installed")
class MinimalPairsTest(unittest.TestCase):
    def test_pairs_differ_in_one_word_and_in_action(self):
        from veya_model.train import minimal_pairs

        pairs = minimal_pairs({"call {subject}": "command.call.contact", "call {number}": "command.call",
                               "turn the flashlight on": "device.torch.on", "turn the flashlight off": "device.torch.off",
                               "visit {subject}": "command.link", "agenda {subject}": "calendar.day",
                               "call {person} now": "command.call.contact"})
        self.assertEqual(pairs["call {subject}"], ["call {number}"])
        self.assertEqual(pairs["turn the flashlight on"], ["turn the flashlight off"])
        self.assertNotIn("visit {subject}", pairs)  # only the placeholder is shared
        self.assertNotIn("call {person} now", pairs.get("call {subject}", []))  # same action


@unittest.skipUnless(HAS_TORCH, "training requirements not installed")
class TeachersTest(unittest.TestCase):
    def test_several_teachers_average_their_cosines(self):
        from unittest import mock

        from veya_model import train

        a = F.normalize(torch.randn(3, 4), dim=-1)
        b = F.normalize(torch.randn(3, 6), dim=-1)
        real = train.teacher_embeddings
        fake = {"a": a, "b": b}
        with mock.patch.object(train, "teacher_embeddings", side_effect=lambda n, *rest: fake[n]):
            both = real("a,b", ["x", "y", "z"], "request", 1)
        self.assertTrue(torch.allclose(both @ both.T, ((a @ a.T) + (b @ b.T)) / 2, atol=1e-6))


@unittest.skipUnless(HAS_TORCH, "training requirements not installed")
class CardViewTest(unittest.TestCase):
    def test_a_card_at_the_mean_of_its_examples_costs_nothing(self):
        from types import SimpleNamespace

        from veya_model.pairs import teacher_view
        from veya_model.train import Trainer

        torch.manual_seed(2)
        tok = encoder.train_tokenizer(TEXTS + ["record a video", "film a clip", "say goodbye", "bye", "see you"], 200)
        model = DualEncoder(Config(vocab=tok.get_vocab_size(), dim=32, layers=1, heads=2, ff=64, tags=3,
                                   embedding=16, scope=1)).eval()
        cards = ["action: a\nsays: Record a video\nslots: none\nexamples: record a video | film a clip",
                 "action: b\nsays: Say goodbye\nslots: none\nexamples: bye | see you"]
        self.assertEqual(teacher_view(cards[0]), ["record a video", "film a clip"])
        fake = SimpleNamespace(s=SimpleNamespace(view_cards=8), rng=random.Random(0), tok=tok, model=model)
        targets = []
        for c in cards:
            ids, mask, _ = encoder.encode(tok, teacher_view(c), 64)
            with torch.no_grad():
                targets.append(F.normalize(model.request_parts(ids, mask)["semantic"].mean(0), dim=-1))
        a = torch.cat([torch.stack(targets) * 0.8, torch.full((2, 1), 0.6)], 1)
        self.assertAlmostEqual(Trainer._card_view(fake, cards, a).item(), 0.0, places=5)
        self.assertGreater(Trainer._card_view(fake, cards, a.flip(0)).item(), 0.0)
