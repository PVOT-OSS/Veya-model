<!--
SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
SPDX-License-Identifier: Apache-2.0
-->

# Veya model

The models behind [Veya](https://github.com/PVOT-OSS/Veya), an Android assistant that runs entirely on
the phone and has no internet permission. This repository holds everything needed to build them from
scratch: data generation, training, evaluation, export to LiteRT, model cards and the contract the app
relies on.

## What we build

| Model | What it does | Where it runs | Size target |
| --- | --- | --- | --- |
| **Request + action encoders** | Match a request to the best action by meaning: built-in intents, actions third-party apps declare through the SDK (understood with no retraining), quick replies, search results; slot tagging; "does this need the writer?" | Inside the APK, CPU via LiteRT | 3–8 MB int8, p99 ≤ 3 ms |
| **Personal layer** | Learns the user's own phrasings and names overnight on the phone; kept only if it passes a personal exam | On the phone, trained on the phone | kilobytes |
| **Writer** | Summaries, message and email drafts, replies | Optional: Play AI pack or imported file | fine-tuned Apache-2.0 base (Qwen3-0.6B by default) |

The design is in `docs/architecture.md`, the plan and its sources in `docs/roadmap.md`; the reasoning is in Veya's research note
(`apps-skills/veya/veya-pvot/reference/research/own-model.md`).

## Ground rules

- **Licence-clean data only.** Every dataset is listed in `data/sources.toml` with its licence and how we
  may use it. See `docs/data-policy.md`.
- **No outputs from forbidden models** in training data: never Jev, OpenAI, Anthropic, the Gemini API or
  Llama-family models. Paraphrases come only from the allowed teachers in `docs/data-policy.md`.
- **Veya's lexicon is the source of truth** for intents and slots. We read it at a pinned Veya commit
  (`veya.toml`), never copy and edit it here.
- **The contract** in `docs/contract.md` is what the app depends on; changing it means a new contract
  version and a matching change in Veya.
- Everything must be reproducible from this repository: data cards, seeds, pinned inputs.

## Layout

```
veya_model/      Python package
  lexicon.py     reads Veya's .lex files (same format as Veya's Lexicon.kt)
  javaregex.py   runs Veya's Java regular expressions on Python's re
  matcher.py     resolves text to an intent and slots exactly like Veya's phrase rules
  expand.py      turns lexicon phrases into labelled sentences, refereed by the matcher
  cards.py       action cards, built exactly like Veya's ActionCards.kt (golden files in data/lexicon/action-cards/)
  dataset.py     request–action pairs, splits by template, held-out actions, cleaning
  negatives.py   hard negatives: confusable intents, wrong slot kinds, near-miss slot values
  external.py    MASSIVE, CLINC150, SNIPS: pinned downloads, loaders, mapping to Veya's actions
  contamination.py  word n-gram overlap between training and every test set
  ambiguity.py   requests where Veya's rules ask which of two actions (for the clarify margin)
  build.py       builds all of the above into data/generated/ and writes the data card
  teacher.py     the pinned, allow-listed embedding teacher (multilingual-e5-small) for distillation
  pairs.py       what each training stage reads: public intents as cards, card pools, Veya's test sentences,
                 needs_writer labels, BIO slot tags
  calibration.py temperature, abstain threshold, clarify margin, ECE (standard library only)
  encoder.py     the dual encoder: shared transformer, request/action heads, slot tagger, tokenizer
  train.py       three-stage training on CPU (broad pairs → hard negatives → Veya data with replay), none as a
                 learned score, varied and renamed cards, leave-out, distillation
  evaluate.py    the roadmap's gates: accuracy, held-out actions, hard negatives, abstention, forgetting
  export.py      one int8 LiteRT file with request and action signatures, ONNX fallback, release files, latency
data/            source manifest, label mappings, pinned lexicon snapshot; data/generated/ and
                 data/cache/ (downloads) are never committed
docs/            contract, data policy, roadmap, matcher notes, data card, results/
tests/           unit tests (python3 -m unittest)
tools/           helper scripts (lexicon sync)
```

## Getting started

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

## Training the prototype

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

## Licence

Code and documentation: Apache-2.0 (`LICENSES/Apache-2.0.txt`). The licence for released model weights is
decided per release and stated in its model card. Contributions are accepted under the Developer
Certificate of Origin; see `CONTRIBUTING.md`.
