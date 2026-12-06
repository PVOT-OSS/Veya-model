# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""The embedding teacher for distillation: multilingual-e5-small (MIT), run offline and never shipped.

Only teachers on the allow-list in docs/data-policy.md may be used; each is pinned in data/teachers.toml by
revision and by the SHA-256 of every file read. The teacher never writes text: it only scores how close a
request is to a card, and the student learns to rank cards the same way.

    python3 -m veya_model.teacher fetch      # the pinned files into data/cache/teachers/

Needs onnxruntime and tokenizers (requirements-train.txt).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tomllib
import urllib.request
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data/teachers.toml"
CACHE = ROOT / "data/cache/teachers"
DEFAULT = "multilingual-e5-small"
# docs/data-policy.md, "Teachers": the embedding and distillation teachers this code may load.
ALLOWED = {"multilingual-e5-small": "MIT", "multilingual-e5-base": "MIT", "multilingual-e5-large": "MIT",
           "mmbert-small": "MIT"}


class IntegrityError(RuntimeError):
    pass


def manifest(path: Path = MANIFEST) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def pin(name: str = DEFAULT, path: Path = MANIFEST) -> dict:
    entry = manifest(path)[name]
    if ALLOWED.get(name) != entry["licence"]:
        raise IntegrityError(f"{name} is not an allowed teacher (docs/data-policy.md)")
    return entry


def fetch(name: str = DEFAULT, cache: Path = CACHE) -> Path:
    entry = pin(name)
    target = cache / name
    target.mkdir(parents=True, exist_ok=True)
    for remote, digest in entry["files"].items():
        local = target / Path(remote).name
        if not local.exists() or _sha256(local) != digest:
            url = entry["download"].format(revision=entry["revision"], file=remote)
            print(f"{name}: {url}", file=sys.stderr)
            urllib.request.urlretrieve(url, local)  # noqa: S310 (pinned https URL)
        if _sha256(local) != digest:
            raise IntegrityError(f"{local}: SHA-256 differs from data/teachers.toml")
    return target


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Teacher:
    """L2-normalised e5 embeddings: `query: ` for requests, `passage: ` for cards, mean-pooled."""

    def __init__(self, name: str = DEFAULT, cache: Path = CACHE, threads: int = 16, verify: bool = True):
        import onnxruntime
        from tokenizers import Tokenizer

        entry = pin(name)
        folder = cache / name
        files = {Path(remote).name: digest for remote, digest in entry["files"].items()}
        if verify:
            for local, digest in files.items():
                if _sha256(folder / local) != digest:
                    raise IntegrityError(f"{folder / local}: run `python3 -m veya_model.teacher fetch`")
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.max_length = int(entry.get("max_length", 128))
        self.tok.enable_truncation(self.max_length)
        self.prefixes = name.startswith("multilingual-e5")
        self.torch = None
        if entry.get("runtime") == "torch":  # a masked-language encoder: transformers, weights only, mean-pooled
            import torch
            from transformers import AutoConfig, AutoModel

            torch.set_num_threads(threads)
            config = AutoConfig.from_pretrained(str(folder))
            model = AutoModel.from_config(config)
            state = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
            state = {k.removeprefix("model."): v for k, v in state.items()}
            missing, _ = model.load_state_dict(state, strict=False)
            if missing:
                raise IntegrityError(f"{name}: weights missing {missing[:5]}")
            self.torch = model.eval()
            return
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = onnxruntime.InferenceSession(str(folder / "model.onnx"), options, ["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def embed(self, texts: Sequence[str], kind: str, batch: int = 128):
        import numpy as np

        prefix = {"request": "query: ", "card": "passage: "}[kind] if self.prefixes else ""
        out = []
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths share a batch
        for start in range(0, len(order), batch):
            chunk = [prefix + texts[i] for i in order[start : start + batch]]
            enc = self.tok.encode_batch(chunk)
            n = max(len(e.ids) for e in enc)
            ids = np.zeros((len(enc), n), dtype=np.int64)
            mask = np.zeros((len(enc), n), dtype=np.int64)
            for j, e in enumerate(enc):
                ids[j, : len(e.ids)] = e.ids
                mask[j, : len(e.ids)] = 1
            if self.torch is not None:
                import torch

                with torch.no_grad():
                    hidden = self.torch(input_ids=torch.from_numpy(ids), attention_mask=torch.from_numpy(mask)
                                        ).last_hidden_state.float().numpy()
            else:
                feed = {"input_ids": ids, "attention_mask": mask}
                if "token_type_ids" in self.inputs:
                    feed["token_type_ids"] = np.zeros_like(ids)
                hidden = self.session.run(None, feed)[0]
            m = mask[:, :, None].astype(np.float32)
            pooled = (hidden * m).sum(1) / m.sum(1)
            out.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
        stacked = np.concatenate(out) if out else np.zeros((0, 384), dtype=np.float32)
        result = np.empty_like(stacked)
        result[order] = stacked
        return result


def words(name: str = DEFAULT, cache: Path = CACHE) -> list[str]:
    """Whole lower-case ASCII words of at least three letters in the teacher's own tokenizer vocabulary (the
    pinned tokenizer.json, MIT): inputs for distilling what single words mean, so that a word no training
    request contains ("reply", "clip") still lands next to its synonyms. A word list, not generated text."""
    import json

    pin(name)
    vocab = json.loads((cache / name / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    pieces = (item[0] if isinstance(item, list) else item for item in vocab)
    return sorted({p[1:] for p in pieces if p.startswith("\u2581") and len(p) >= 4 and p[1:].isascii()
                   and p[1:].isalpha() and p[1:].islower()})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m veya_model.teacher", description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["fetch"])
    parser.add_argument("--name", default=DEFAULT)
    args = parser.parse_args(argv)
    print(fetch(args.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
