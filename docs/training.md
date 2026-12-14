<!--
SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
SPDX-License-Identifier: Apache-2.0
-->

# Building the models

## Data

The repository is self-contained: Veya's lexicon is committed in `data/lexicon/` at the commit pinned in
`veya.toml`, so a fresh clone builds and tests on its own.

```sh
python3 -m unittest discover -s tests      # run the tests (Python 3.12+, standard library only)
python3 -m veya_model.expand --per-phrase 20 --seed 1 --out data/generated/sample.jsonl
```

The second command writes one labelled sentence per line,
`{"text", "intent", "slots": [{"name", "start", "end", "value"}]}`, and prints per intent how many
sentences were kept and why others were dropped. A sentence is kept only if the matcher (Veya's phrase
rules in Python, see `docs/matcher.md`) resolves it to the same intent and slot values; the same seed
always gives the same file.

The whole phase-1 data set (action cards, request–action pairs split by template with some actions held out,
hard negatives, MASSIVE/CLINC150/SNIPS mapped to Veya's actions, the contamination check and the data card):

```sh
python3 -m veya_model.external fetch                      # pinned downloads into data/cache/, checked by SHA-256
python3 -m veya_model.build --seed 1 --card docs/data-card.md
python3 -m veya_model.build --no-external                 # only Veya's lexicon, no downloads
```

`docs/data-card.md` lists every source, licence and revision and the counts per action and split; the
same seed gives the same bytes. Public data sets are read only when `data/sources.toml` marks them `train`,
and their labels map to Veya's actions through the reviewed tables in `data/mappings/`.

```python
from veya_model.matcher import english

english().resolve("Hey Veya, set a timer for 10 minutes").match.slots   # {'subject': '10 minutes'}
```

## Training

Training needs PyTorch and the export tools (`requirements-train.txt`, CPU builds, about 2 GB) in a
virtual environment that is never committed:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements-train.txt
# or: python3 -m venv .venv && .venv/bin/pip install -r requirements-train.txt

python3 -m veya_model.build --seed 1                                  # data/generated/ (above)
python3 -m veya_model.teacher fetch                                   # the pinned teacher, checked by SHA-256
.venv/bin/python -m veya_model.train --seed 1 --out runs/p21          # two to three hours on 8 CPU threads
.venv/bin/python -m veya_model.evaluate runs/p21                      # runs/p21/metrics.json
.venv/bin/python -m veya_model.export runs/p21 --out exports/phase-2.1 --version 0.2.0
# .tflite (both signatures), .onnx, tokenizer.json, actions.json, labels.json, SHA256SUMS
```

`runs/` and `exports/` are gitignored; results with their settings and seeds are written up in
`docs/results/`. The tests for the training code run only when PyTorch is installed
(`.venv/bin/python -m unittest discover -s tests`); the plain `python3` run skips them.

## Keeping in step with Veya

Veya owns the lexicon; this repository follows it deliberately, never silently.

```sh
python3 tools/sync_lexicon.py --check      # with ../Veya checked out: did Veya's intents change?
python3 tools/sync_lexicon.py --to HEAD    # pin Veya's current HEAD and update data/lexicon/
```

Commit a sync on its own ("feat: Follow Veya's lexicon at <commit>") with the intents it adds or removes,
so every model release can say exactly which Veya it was built for. Going the other way, the app accepts a
model only if `docs/contract.md`'s version and the model's `labels.json` match what it has handlers for.
