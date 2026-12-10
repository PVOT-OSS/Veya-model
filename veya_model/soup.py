# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""A trained run's weights pulled part of the way back to the stage-1 model it started from (weight-space
ensembling, "WiSE-FT": Wortsman et al., 2022). Stages 2 and 3 start from that stage 1, so every weight has a
partner; the mix keeps more of stage 1's public task (forgetting) for a little of Veya's.

    .venv/bin/python -m veya_model.soup runs/p2 --alpha 0.8 --out runs/p2-a80   # 0.8 of p2, 0.2 of its stage 1

The output is a run like any other (`evaluate`, `export`); its `train.json` keeps the run's, with `soup` added.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import torch

from veya_model import encoder


def mix(final: dict, base: dict, alpha: float) -> dict:
    """alpha · final + (1 − alpha) · base for every floating-point tensor both have; the rest from [final]."""
    out = {}
    for name, value in final.items():
        partner = base.get(name)
        if partner is not None and value.is_floating_point() and partner.shape == value.shape:
            out[name] = alpha * value + (1 - alpha) * partner
        else:
            out[name] = value
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("--base", type=Path, help="the stage-1 model (default: the run's --init)")
    parser.add_argument("--alpha", type=float, required=True, help="share of the run's own weights")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    log = json.loads((args.run / "train.json").read_text(encoding="utf-8"))
    base = args.base or Path(log["init"])
    model, tok, tags = encoder.load(args.run)
    if encoder.load(base)[2] != tags:
        raise ValueError(f"{base} was trained with other slot tags")
    state = torch.load(base / "model.pt", map_location="cpu")
    model.load_state_dict(mix(model.state_dict(), state, args.alpha))
    encoder.save(model, tok, tags, args.out)
    log["soup"] = {"run": str(args.run), "base": str(base), "alpha": args.alpha}
    log["init"] = str(base)  # what evaluate measures forgetting against
    (args.out / "train.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
