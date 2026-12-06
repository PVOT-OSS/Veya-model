# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""The dual encoder (docs/architecture.md): one small transformer backbone shared by the request and the action
encoder, a projection head for each, and a BIO slot tagger on the request side. Needs the training
requirements (`requirements-train.txt`).

The backbone is written with plain matrix operations (no fused attention), so that it exports to LiteRT and
ONNX without special kernels.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from torch import nn

PAD, UNK, CLS, SEP = "[PAD]", "[UNK]", "[CLS]", "[SEP]"
REQUEST_LENGTH = 64  # docs/contract.md: input_ids int32 [1, 64]
CARD_LENGTH = 128  # docs/contract.md: cards are at most 128 tokens


def train_tokenizer(texts: Iterable[str], vocab_size: int = 8000) -> Tokenizer:
    """A lower-case WordPiece tokenizer trained only on the given (training) texts."""
    tok = Tokenizer(models.WordPiece(unk_token=UNK))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True, strip_accents=False, clean_text=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.decoder = decoders.WordPiece()
    trainer = trainers.WordPieceTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=[PAD, UNK, CLS, SEP])
    tok.train_from_iterator(texts, trainer)
    tok.post_processor = processors.TemplateProcessing(
        single=f"{CLS} $A {SEP}", special_tokens=[(CLS, tok.token_to_id(CLS)), (SEP, tok.token_to_id(SEP))]
    )
    return tok


def encode(tok: Tokenizer, texts: Sequence[str], length: int, pad_to_length: bool = False):
    """(input_ids, attention_mask, offsets) as tensors, truncated to [length]; padded to the longest text
    unless [pad_to_length]."""
    batch = tok.encode_batch(list(texts))
    longest = length if pad_to_length else min(length, max(len(e.ids) for e in batch))
    ids = torch.zeros(len(batch), longest, dtype=torch.long)
    mask = torch.zeros(len(batch), longest, dtype=torch.long)
    offsets = []
    for i, e in enumerate(batch):
        n = min(len(e.ids), longest)
        row = e.ids[:n]
        if len(e.ids) > n:  # keep the closing [SEP]
            row = row[:-1] + [e.ids[-1]]
        ids[i, :n] = torch.tensor(row)
        mask[i, :n] = 1
        offs = list(e.offsets[:n]) + [(0, 0)] * (longest - n)
        offs[n - 1] = (0, 0)  # [SEP], also when it replaced a truncated token
        offsets.append(offs)
    return ids, mask, offsets


@dataclass
class Config:
    vocab: int = 8000
    dim: int = 192
    layers: int = 4
    heads: int = 4
    ff: int = 768
    embedding: int = 256
    tags: int = 1
    teacher: int = 0  # width of the teacher's embeddings for distillation heads (0: none); never exported
    max_length: int = CARD_LENGTH
    dropout: float = 0.1
    scope: int = 0  # 1: the last embedding dimension carries a learned in-scope score (see DualEncoder)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Config:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def gelu(x: torch.Tensor) -> torch.Tensor:
    """GELU, tanh form, spelled out: litert-torch 0.10 rejects F.gelu (it lowers to vhlo.fma) but not tanh."""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


class Block(nn.Module):
    """Pre-norm transformer block: self-attention and a GELU feed-forward."""

    def __init__(self, c: Config):
        super().__init__()
        self.heads = c.heads
        self.norm1 = nn.LayerNorm(c.dim)
        self.qkv = nn.Linear(c.dim, 3 * c.dim)
        self.out = nn.Linear(c.dim, c.dim)
        self.norm2 = nn.LayerNorm(c.dim)
        self.up = nn.Linear(c.dim, c.ff)
        self.down = nn.Linear(c.ff, c.dim)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.heads
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, h, d // h).permute(2, 0, 3, 1, 4)
        att = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(d // h)) + bias
        att = self.drop(torch.softmax(att, dim=-1))
        y = torch.matmul(att, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.drop(self.out(y))
        return x + self.drop(self.down(gelu(self.up(self.norm2(x)))))


class Backbone(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.tokens = nn.Embedding(c.vocab, c.dim)
        self.positions = nn.Embedding(c.max_length, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.LayerNorm(c.dim)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        n = ids.shape[1]
        positions = torch.arange(n, device=ids.device).unsqueeze(0)
        x = self.drop(self.tokens(ids) + self.positions(positions))
        bias = (1.0 - mask.to(x.dtype))[:, None, None, :] * -1e4
        for block in self.blocks:
            x = block(x, bias)
        return self.norm(x)


def mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.to(x.dtype).unsqueeze(-1)
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


class DualEncoder(nn.Module):
    """With `scope`, the embeddings keep the contract's shape and dot-product scoring, but their last dimension is
    no longer free: a request's is s = tanh(scope_head(pooled)), every card's the same learned constant c, and the
    other 255 dimensions are the normalised semantic embedding scaled to keep unit length. A score is then
    sqrt(1-s²)·sqrt(1-c²)·cos(semantic) + s·c: the request's in-scope score s moves all its card scores together
    against `none`'s constant, without changing which card ranks first. `none` becomes a per-request decision
    learned from out-of-scope requests, with no new output and nothing new for the app to compute."""

    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.backbone = Backbone(c)
        self.request_head = nn.Linear(c.dim, c.embedding)
        self.action_head = nn.Linear(c.dim, c.embedding)
        self.slot_head = nn.Linear(c.dim, c.tags)
        self.writer_head = nn.Linear(c.dim, 1)
        self.log_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        # `none` is no card: a request is out of scope when every card's cosine stays below this score.
        self.none_score = nn.Parameter(torch.tensor(0.4))
        if c.teacher:
            self.teach_request = nn.Linear(c.dim, c.teacher)
            self.teach_action = nn.Linear(c.dim, c.teacher)
        if c.scope:
            self.scope_head = nn.Linear(c.dim, 1)
            nn.init.zeros_(self.scope_head.weight)
            nn.init.zeros_(self.scope_head.bias)
            self.scope_card = nn.Parameter(torch.tensor(0.5))  # c = tanh(scope_card)

    def _with_scope(self, semantic: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """[b, 255] unit semantic part and [b] scope in (-1, 1) -> [b, 256] unit embedding."""
        return torch.cat([semantic * torch.sqrt(1.0 - s * s).unsqueeze(-1), s.unsqueeze(-1)], -1)

    def request_parts(self, ids, mask) -> dict:
        """Everything the request side computes: `embedding` (scored), `semantic` (the unit semantic embedding,
        the embedding itself without scope), `scope_logit` (or None), `slot_logits`, `writer_logit`, `pooled`."""
        x = self.backbone(ids, mask)
        pooled = mean_pool(x, mask)
        raw = self.request_head(pooled)
        out = {"slot_logits": self.slot_head(x), "writer_logit": self.writer_head(pooled).squeeze(-1),
               "pooled": pooled, "scope_logit": None}
        if self.config.scope:
            semantic = F.normalize(raw[:, :-1], dim=-1)
            logit = self.scope_head(pooled).squeeze(-1)
            out.update(semantic=semantic, scope_logit=logit, embedding=self._with_scope(semantic, torch.tanh(logit)))
        else:
            out["semantic"] = out["embedding"] = F.normalize(raw, dim=-1)
        return out

    def request_features(self, ids, mask):
        """(embedding [b, 256], slot logits [b, n, tags], needs_writer logit [b], pooled backbone [b, dim])."""
        p = self.request_parts(ids, mask)
        return p["embedding"], p["slot_logits"], p["writer_logit"], p["pooled"]

    def request(self, ids, mask):
        """(L2-normalised embedding [b, 256], slot logits [b, n, tags])."""
        emb, slots, _, _ = self.request_features(ids, mask)
        return emb, slots

    def action_features(self, ids, mask):
        pooled = mean_pool(self.backbone(ids, mask), mask)
        raw = self.action_head(pooled)
        if self.config.scope:
            c = torch.tanh(self.scope_card).expand(len(raw))
            return self._with_scope(F.normalize(raw[:, :-1], dim=-1), c), pooled
        return F.normalize(raw, dim=-1), pooled

    def action(self, ids, mask):
        return self.action_features(ids, mask)[0]

    def scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(max=100.0)


class RequestModel(nn.Module):
    """The request encoder as exported, with the contract's names: input_ids, attention_mask int32 [1, 64] →
    embedding [1, 256], slot_logits [1, 64, tags], needs_writer [1, 1] (a probability)."""

    def __init__(self, model: DualEncoder):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        embedding, slot_logits, writer, _ = self.model.request_features(input_ids.long(), attention_mask.long())
        return {"embedding": embedding, "slot_logits": slot_logits, "needs_writer": torch.sigmoid(writer).unsqueeze(-1)}


class ActionModel(nn.Module):
    """The action encoder as exported: input_ids, attention_mask int32 [1, 128] → embedding."""

    def __init__(self, model: DualEncoder):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return {"embedding": self.model.action(input_ids.long(), attention_mask.long())}


def save(model: DualEncoder, tok: Tokenizer, tags: Sequence[str], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    model.config.save(out / "config.json")
    tok.save(str(out / "tokenizer.json"))
    (out / "tags.json").write_text(json.dumps(list(tags)) + "\n", encoding="utf-8")


def load(out: Path) -> tuple[DualEncoder, Tokenizer, list[str]]:
    model = DualEncoder(Config.load(out / "config.json"))
    state = torch.load(out / "model.pt", map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith(("writer_head", "none_score", "scope_")) for k in missing):
        raise ValueError(f"{out}: model.pt does not fit config.json ({missing}, {unexpected})")
    model.eval()
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    tags = json.loads((out / "tags.json").read_text(encoding="utf-8"))
    return model, tok, tags
