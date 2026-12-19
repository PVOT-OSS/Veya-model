# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Exports a trained run as the release files in docs/contract.md and measures size and CPU latency.

    .venv/bin/python -m veya_model.export runs/p21 --out exports/phase-2.1 --version 0.2.0

Writes to `--out`:

| File | How |
| --- | --- |
| `veya-encoders-<version>.tflite` | one LiteRT file with two signatures, `request` and `action`, sharing the backbone's weights (litert-torch), then int8 weights with ai-edge-quantizer (`dynamic_wi8_afp32`) |
| `*-float.tflite` | the same before quantisation, for comparison |
| `veya-request-<version>.onnx`, `veya-action-<version>.onnx` (+ `-int8`) | ONNX fallback (torch.onnx; onnxruntime dynamic int8) |
| `tokenizer.json`, `actions.json`, `labels.json`, `SHA256SUMS` | as in the contract; embeddings in `actions.json` come from the int8 `action` signature |
| `export.json` | sizes, agreement with the PyTorch model, test top-1 with the int8 file, latency on this machine |

Latency is single-threaded on this machine's CPU, not a phone: one request through the request signature plus
scoring 1,000 cached action embeddings, p50 and p99 over many runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import tomllib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch

from veya_model import encoder
from veya_model.encoder import CARD_LENGTH, REQUEST_LENGTH, ActionModel, RequestModel
from veya_model.pairs import GENERATED, Data

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = "0.5"


def _contract_version() -> str:
    text = (ROOT / "docs/contract.md").read_text(encoding="utf-8")
    marker = "version "
    at = text.find(marker, text.find("# Contract"))
    return text[at + len(marker) :].split(")")[0].strip() if at >= 0 else CONTRACT


def _inputs(length: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.zeros(1, length, dtype=torch.int32)
    mask = torch.zeros(1, length, dtype=torch.int32)
    ids[0, :3] = torch.tensor([2, 5, 3], dtype=torch.int32)
    mask[0, :3] = 1
    return ids, mask


def to_tflite(modules: dict[str, tuple[torch.nn.Module, int]], path: Path) -> Path:
    """One .tflite with a signature per module ({name: (module, input length)}), weights shared."""
    import litert_torch

    builder = None
    for name, (module, length) in modules.items():
        ids, mask = _inputs(length)  # keyword inputs and dict outputs keep the contract's tensor names
        kwargs = {"input_ids": ids, "attention_mask": mask}
        builder = (litert_torch if builder is None else builder).signature(name, module.eval(), sample_kwargs=kwargs)
    builder.convert().export(str(path))
    return path


def quantize_tflite(source: Path, target: Path) -> Path:
    from ai_edge_quantizer import quantizer, recipe

    q = quantizer.Quantizer(str(source))
    q.load_quantization_recipe(recipe.dynamic_wi8_afp32())
    q.quantize().export_model(str(target), overwrite=True)
    return target


def to_onnx(module: torch.nn.Module, length: int, path: Path, outputs: Sequence[str]) -> Path:
    torch.onnx.export(
        module.eval(), _inputs(length), str(path), input_names=["input_ids", "attention_mask"],
        output_names=list(outputs), opset_version=17, dynamo=False,
    )
    return path


def quantize_onnx(source: Path, target: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(source), str(target), weight_type=QuantType.QInt8)
    return target


class TFLite:
    """Runs one signature of a .tflite file on LiteRT's CPU interpreter; outputs in sorted name order
    (embedding, needs_writer, slot_logits)."""

    def __init__(self, path: Path, signature: str, threads: int = 1):
        from ai_edge_litert.interpreter import Interpreter

        self.interpreter = Interpreter(model_path=str(path), num_threads=threads)
        self.runner = self.interpreter.get_signature_runner(signature)
        self.outputs = sorted(self.runner.get_output_details())

    def __call__(self, ids: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
        out = self.runner(input_ids=ids, attention_mask=mask)
        return [out[k] for k in self.outputs]


class Onnx:
    def __init__(self, path: Path, threads: int = 1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def __call__(self, ids: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
        return self.session.run(None, {"input_ids": ids, "attention_mask": mask})


def padded(tok, texts: Sequence[str], length: int) -> tuple[np.ndarray, np.ndarray]:
    ids, mask, _ = encoder.encode(tok, texts, length, pad_to_length=True)
    return ids.numpy().astype(np.int32), mask.numpy().astype(np.int32)


def latency(run: Callable, ids: np.ndarray, mask: np.ndarray, cache: np.ndarray, n: int = 2000) -> dict:
    """Milliseconds for one request: encoder + dot products against [cache] + argmax."""
    for _ in range(50):
        run(ids, mask)
    times = []
    for _ in range(n):
        start = time.perf_counter()
        emb = run(ids, mask)[0]
        int(np.argmax(cache @ emb.reshape(-1)))
        times.append((time.perf_counter() - start) * 1000)
    times.sort()
    return {"p50_ms": round(times[n // 2], 3), "p99_ms": round(times[int(n * 0.99)], 3), "runs": n}


def embedding_of(outputs: list[np.ndarray]) -> np.ndarray:
    """The [1, 256] output among a model's outputs."""
    return next(o for o in outputs if o.shape[-1] == 256 and o.ndim == 2)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(run: Path, out: Path, data: Data, version: str, rows: int, search: bool = False) -> dict:
    torch.set_num_threads(8)
    model, tok, tags = encoder.load(run)
    out.mkdir(parents=True, exist_ok=True)
    request, action = RequestModel(model), ActionModel(model)
    files = {
        "float": out / f"veya-encoders-{version}-float.tflite",
        "int8": out / f"veya-encoders-{version}.tflite",
        "request_onnx": out / f"veya-request-{version}.onnx",
        "action_onnx": out / f"veya-action-{version}.onnx",
        "request_onnx_int8": out / f"veya-request-{version}-int8.onnx",
        "action_onnx_int8": out / f"veya-action-{version}-int8.onnx",
    }
    report: dict = {"version": version, "errors": {}}

    def attempt(name: str, fn: Callable) -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - every failure is written down in export.json
            report["errors"][name] = f"{type(e).__name__}: {e}"[:2000]
            print(f"{name} failed: {e}", file=sys.stderr)

    signatures = {"request": (request, REQUEST_LENGTH), "action": (action, CARD_LENGTH)}
    attempt("tflite", lambda: to_tflite(signatures, files["float"]))
    if files["float"].exists():
        attempt("quantize", lambda: quantize_tflite(files["float"], files["int8"]))
    attempt("onnx_request", lambda: to_onnx(request, REQUEST_LENGTH, files["request_onnx"],
                                            ["embedding", "slot_logits", "needs_writer"]))
    attempt("onnx_action", lambda: to_onnx(action, CARD_LENGTH, files["action_onnx"], ["embedding"]))
    for side in ("request", "action"):
        if files[f"{side}_onnx"].exists():
            attempt(f"quantize_onnx_{side}", lambda s=side: quantize_onnx(files[f"{s}_onnx"], files[f"{s}_onnx_int8"]))
    report["sizes_bytes"] = {k: p.stat().st_size for k, p in files.items() if p.exists()}

    runners: dict[str, Callable] = {}
    for key in ("float", "int8"):
        if files[key].exists():
            runners[f"request_{key}"] = TFLite(files[key], "request")
            runners[f"action_{key}"] = TFLite(files[key], "action")
    for key in ("request_onnx", "action_onnx", "request_onnx_int8", "action_onnx_int8"):
        if files[key].exists():
            runners[key] = Onnx(files[key])
    if files["int8"].exists():
        from ai_edge_litert.interpreter import Interpreter

        report["signatures"] = Interpreter(model_path=str(files["int8"])).get_signature_list()

    # Agreement with PyTorch on real requests and cards
    test = data.splits["test"]
    sample = [r["text"] for r in test[:: max(1, len(test) // 200)]][:200]
    cards = [c["text"] for c in data.cards]
    rid, rmask = padded(tok, sample, REQUEST_LENGTH)
    cid, cmask = padded(tok, cards, CARD_LENGTH)
    with torch.no_grad():
        ref_q = model.request(torch.from_numpy(rid).long(), torch.from_numpy(rmask).long())[0].numpy()
        ref_a = model.action(torch.from_numpy(cid).long(), torch.from_numpy(cmask).long()).numpy()
        ref_w = torch.sigmoid(model.request_features(torch.from_numpy(rid).long(), torch.from_numpy(rmask).long())[2]).numpy()
    report["cosine_to_pytorch"] = {}
    for key, run_fn in runners.items():
        is_request = key.startswith("request")
        ids, mask, ref = (rid, rmask, ref_q) if is_request else (cid, cmask, ref_a)
        outs = [run_fn(ids[i : i + 1], mask[i : i + 1]) for i in range(len(ids))]
        cos = [cosine(embedding_of(o), ref[i]) for i, o in enumerate(outs)]
        entry = {"min": round(min(cos), 5), "mean": round(float(np.mean(cos)), 5)}
        if is_request:
            writer = [float(next(x for x in o if x.size == 1).reshape(-1)[0]) for o in outs]
            entry["needs_writer_max_abs_diff"] = round(float(np.max(np.abs(np.array(writer) - ref_w))), 5)
        report["cosine_to_pytorch"][key] = entry

    # Test top-1 (cards and none) with each format, on the first [rows] test rows
    metrics = json.loads((run / "metrics.json").read_text()) if (run / "metrics.json").exists() else {}
    # the evaluation's validation-fitted score when there is one (calibration.fit_none_score), else the trained one
    none_score = metrics.get("calibration", {}).get("none_score", model.none_score.item())
    actions = [c["action"] for c in data.cards] + ["none"]
    subset = test[:rows] if rows else test
    sid, smask = padded(tok, [r["text"] for r in subset], REQUEST_LENGTH)
    gold = [r["action"] for r in subset]
    report["test_top1"] = {"rows": len(subset)}
    with torch.no_grad():
        q = model.request(torch.from_numpy(sid).long(), torch.from_numpy(smask).long())[0].numpy()
    report["test_top1"]["pytorch"] = _top1(q, ref_a, none_score, actions, gold)
    pairs = {"tflite_float": ("request_float", "action_float"), "tflite_int8": ("request_int8", "action_int8"),
             "onnx_float": ("request_onnx", "action_onnx"), "onnx_int8": ("request_onnx_int8", "action_onnx_int8")}
    cache_embeddings = None
    for name, (rk, ak) in pairs.items():
        if rk in runners and ak in runners:
            a = np.concatenate([embedding_of(runners[ak](cid[i : i + 1], cmask[i : i + 1])) for i in range(len(cid))])
            q = np.concatenate([embedding_of(runners[rk](sid[i : i + 1], smask[i : i + 1])) for i in range(len(sid))])
            report["test_top1"][name] = _top1(q, a, none_score, actions, gold)
            if name == "tflite_int8":
                cache_embeddings = a
    if cache_embeddings is None:
        cache_embeddings = ref_a

    # Latency: one request + 1,000 cached actions, single thread
    rng = np.random.default_rng(0)
    cache = rng.standard_normal((1000, 256)).astype(np.float32)
    cache /= np.linalg.norm(cache, axis=1, keepdims=True)
    one_ids, one_mask = padded(tok, ["set a timer for ten minutes"], REQUEST_LENGTH)
    card_ids, card_mask = padded(tok, [cards[0]], CARD_LENGTH)
    report["latency_this_cpu_1_thread"] = {}
    for key, run_fn in runners.items():
        if key.startswith("request"):
            report["latency_this_cpu_1_thread"][key] = latency(run_fn, one_ids, one_mask, cache)
        else:
            report["latency_this_cpu_1_thread"][key] = latency(run_fn, card_ids, card_mask, cache[:1], n=300)
    import platform

    report["machine"] = {"cpu": _cpu(), "python": platform.python_version()}

    # Release files from the contract
    tok.save(str(out / "tokenizer.json"))
    (out / "actions.json").write_text(json.dumps(
        [{k: c[k] for k in ("action", "says", "slots", "examples", "text")}
         | {"embedding": [round(float(x), 6) for x in e]} for c, e in zip(data.cards, cache_embeddings)],
        ensure_ascii=False) + "\n", encoding="utf-8")
    veya = tomllib.loads((ROOT / "veya.toml").read_text(encoding="utf-8"))["veya"]
    calibration = {k: v for k, v in metrics.get("calibration", {}).items() if k != "utility_weights"}
    labels = {
        "contract": _contract_version(),
        "model_version": version,
        "lexicon_commit": veya["commit"],
        "actions": [c["action"] for c in data.cards],
        "slots": sorted({s["name"] for c in data.cards for s in c["slots"]}),
        "tags": tags,
        "signatures": {"request": {"inputs": ["input_ids", "attention_mask"], "length": REQUEST_LENGTH,
                                   "outputs": ["embedding", "slot_logits", "needs_writer"]},
                       "action": {"inputs": ["input_ids", "attention_mask"], "length": CARD_LENGTH,
                                  "outputs": ["embedding"]}},
        "calibration": calibration | {"none_score": round(none_score, 6)},
        "needs_writer_threshold": 0.5,
        "prototype": True,
    }
    # Only a release that passed its search bar says how close an item must be to mean a search; without it the
    # app searches by words alone.
    threshold = metrics.get("search", {}).get("threshold")
    if search:
        if threshold is None:
            raise ValueError(f"{run}/metrics.json has no search threshold")
        labels["search_threshold"] = threshold
    (out / "labels.json").write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
    shipped = [files["int8"], out / "tokenizer.json", out / "actions.json", out / "labels.json"]
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in shipped if p.exists()))
    report["release_bytes"] = sum(p.stat().st_size for p in shipped if p.exists())
    (out / "export.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _top1(q: np.ndarray, a: np.ndarray, none_score: float, actions, gold) -> float:
    scores = np.concatenate([q @ a.T, np.full((len(q), 1), none_score, dtype=np.float32)], 1)
    pred = scores.argmax(1)
    return round(100.0 * sum(actions[p] == g for p, g in zip(pred, gold)) / max(1, len(gold)), 2)


def _cpu() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=GENERATED)
    parser.add_argument("--version", default="0.2.0-proto")
    parser.add_argument("--rows", type=int, default=0, help="test rows for the top-1 check (0: all)")
    parser.add_argument("--search", action="store_true", help="ship the fitted search threshold (labels.json)")
    args = parser.parse_args(argv)
    report = export(args.run, args.out, Data.load(args.data), args.version, args.rows, args.search)
    print(json.dumps({k: v for k, v in report.items() if k != "cosine_to_pytorch"}, indent=2))
    return 0 if not report["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
