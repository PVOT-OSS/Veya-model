<!--
SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
SPDX-License-Identifier: Apache-2.0
-->

# Contract with the Veya app (draft, version 0)

What a released task model promises the app, and what the app promises the model. Both repositories test
against this document. Version 0 is a draft: nothing ships until version 1 is agreed.

## Labels come from Veya's lexicon

- **Intents** are the `[intent id]` sections of Veya's `lexicon/<language>.lex` at the pinned commit
  (`veya.toml`), e.g. `command.timer`, `calendar.next`, `talk.greeting`.
- **Slots** are the `{slot}` names used in those phrases, e.g. `subject`, `number`, `source`, `target`.
- The model also predicts the special intent `none` (out of scope) so Veya can abstain.
- A model release lists the exact intent and slot vocabularies it was trained on (`labels.json`). The app
  refuses a model whose intents it does not have handlers for.

## Files in a release

| File | Content |
| --- | --- |
| `veya-encoder-<version>.tflite` | The encoder with all heads, int8 |
| `tokenizer.json` | Tokenizer, versioned with the model |
| `labels.json` | Contract version, intents, slots, BIO tags, lexicon commit |
| `card.md` | Model card and data card |
| `SHA256SUMS` | Checksums; the app pins the model file by SHA-256 |

## Inputs

- Text is normalised the same way as Veya's `Utterance` (lowercase, curly apostrophes to straight,
  fillers and leading wake words removed) before tokenisation. The normaliser is part of the contract and
  tested in both repositories; here it is `Normalizer` in `veya_model/matcher.py` (`docs/matcher.md`).
- `input_ids`: int32 `[1, 64]`, padded; `attention_mask`: int32 `[1, 64]`.

## Outputs

| Head | Shape | Meaning |
| --- | --- | --- |
| `intent_logits` | float32 `[1, intents]` | One score per intent in `labels.json`, including `none` |
| `slot_logits` | float32 `[1, 64, tags]` | BIO tag scores per token |
| `needs_writer` | float32 `[1, 1]` | Probability that the request needs the writer (open text) |
| `embedding` | float32 `[1, 256]` | L2-normalised sentence embedding for search and the personal layer |

Reply ranking and summary scoring use `embedding` against candidate embeddings; their exact heads are
decided in version 1.

## Budgets on the phone

- p99 ≤ 3 ms per request on Pixel 7 CPU (LiteRT, int8), measured with Veya's benchmark harness.
- File ≤ 8 MB. No allocation per request beyond the interpreter's buffers.

## How the app uses it

The model ranks; Veya decides. The app keeps its exact phrase rules: when they match, they win. The
model is consulted when no phrase matches or several do, and its intent is used only above a calibrated
confidence. Slots the model finds are checked by Veya's own parsers (times, durations, numbers) before use.

## Versioning

Any change to inputs, outputs, normalisation or label rules is a new contract version. A model release
names its contract version; Veya names the versions it accepts.
