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
| **Encoder + task heads** | Intent and slots, "does this need the writer?", quick-reply ranking, summary sentence scoring, search re-ranking, embeddings for on-device semantic search | Inside the APK, CPU via LiteRT | 3–8 MB int8, p99 ≤ 3 ms |
| **Personal layer** | Learns the user's own phrasings and names overnight on the phone; kept only if it passes a personal exam | On the phone, trained on the phone | kilobytes |
| **Writer** | Summaries, message and email drafts, replies | Optional: Play AI pack or imported file | fine-tuned Apache-2.0 base (Qwen3-0.6B by default) |

The plan and its sources are in `docs/roadmap.md`; the reasoning is in Veya's research note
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
data/            source manifest; generated data is not committed
docs/            contract, data policy, roadmap, model cards
tests/           unit tests (python3 -m unittest)
tools/           helper scripts (lexicon sync)
```

## Getting started

```sh
python3 -m unittest discover -s tests      # run the tests
python3 tools/sync_lexicon.py              # copy the pinned lexicon from a local Veya checkout
```

## Licence

Code and documentation: Apache-2.0 (`LICENSES/Apache-2.0.txt`). The licence for released model weights is
decided per release and stated in its model card. Contributions are accepted under the Developer
Certificate of Origin; see `CONTRIBUTING.md`.
