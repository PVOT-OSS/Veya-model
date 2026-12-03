<!--
SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
SPDX-License-Identifier: Apache-2.0
-->

# Contract with the Veya app (draft, version 0.4)

What a released understanding model promises the app, and what the app promises the model. Both repositories
test against this document. Drafts may change freely; nothing ships until version 1 is agreed. The design is
explained in `architecture.md`.

## Labels come from Veya's lexicon

- **Actions** for built-in features are the `[card id]` sections of Veya's `lexicon/<language>.lex` at the
  pinned commit (`veya.toml`), e.g. `command.timer`, `calendar.next`, `talk.greeting`: one per action Veya
  resolves. Out of scope is `none`, which is an outcome, not an action.
- **Slots** are the `{slot}` names used in those phrases, e.g. `subject`, `number`, `source`, `target`.
- A release lists the actions and slots it was trained with (`labels.json`). The app ignores cached actions it
  has no handler for, and the model never invents actions: it only ranks the cards it is given.

## Action cards

The text the action encoder reads. One per action, UTF-8, at most 128 tokens. Veya builds every card on the
phone with one builder (`understanding/…/ActionCards.kt`), for its own actions from the lexicon's `[card]`
sections and for the actions apps declare through the SDK; this repository mirrors it rule for rule
(`veya_model/cards.py`) and reproduces Veya's golden files (`ActionCardsTest`, copied to
`data/lexicon/action-cards/` by every lexicon sync) byte for byte:

```
action: <id>
says: <name>
slots: <slot> (<kind>), … | none
examples: <request> | <request> | …
```

- Text: runs of space, tab, line feed, vertical tab, form feed and carriage return become one space; leading
  and trailing spaces go.
- Examples: also lowercased (root locale), `’` becomes `'`; empty ones, ones containing `|`, and repeats are
  dropped; at most 10 are kept, in their order. `{slot}` marks where a slot's value goes
  ("set a timer for {subject}").
- Kinds: `text`, `number`, `duration`, `time`, `date`, `person`, `place`; anything else becomes `text`.
- Built-in cards: one per `[card id]` section, sorted by id; `slots` are the slots the intent's phrases
  capture, in order of first appearance, with the section's `slot <name>: <kind>` (else `text`). Sections whose
  phrases belong to another action have no card: `compose.email.address` answers on `compose.email`'s card,
  `context.vocabulary.messages` and `summary.context.messages` on their handlers'.
- There is no `none` card (see Outputs). Cards never contain user data.

## Files in a release

| File | Content |
| --- | --- |
| `veya-request-<version>.tflite` | Request encoder + slot tagger, int8 |
| `veya-action-<version>.tflite` | Action encoder, int8 (sharing backbone weights where the runtime allows) |
| `tokenizer.json` | Tokenizer, versioned with the model |
| `actions.json` | Built-in action cards and their precomputed embeddings |
| `labels.json` | Contract version, actions, slots, BIO tags, lexicon commit, calibration (temperature, abstain threshold, clarify margin) |
| `card.md` | Model card and data card |
| `SHA256SUMS` | Checksums; the app pins each file by SHA-256 |

## Inputs

- Requests are normalised exactly like Veya's `Utterance` (lowercase, curly apostrophes to straight, fillers
  removed, wake words removed only at the start, edge punctuation stripped). The normaliser is part of the
  contract and tested in both repositories.
- Optional context tokens, prepended as text: `[hour:<0-23>] [app:<package>] [unread:<0|1>]`. A model must give
  the same answer, within tolerance, when they are absent.
- `input_ids`, `attention_mask`: int32 `[1, 64]`, padded.

## Outputs

| Model | Output | Shape | Meaning |
| --- | --- | --- | --- |
| request | `embedding` | float32 `[1, 256]` | L2-normalised request embedding |
| request | `slot_logits` | float32 `[1, 64, tags]` | BIO tag scores per token |
| request | `needs_writer` | float32 `[1, 1]` | Probability the request asks for open-ended text (route to the writer) |
| action | `embedding` | float32 `[1, 256]` | L2-normalised action-card embedding |

Score = dot product of the two embeddings divided by the calibration temperature, softmax over the candidate
actions. From `labels.json`:

- **abstain:** the best probability is below the abstain threshold, or `none` wins. Veya does nothing and says so.
- **ask:** the best two are within the clarify margin of each other. Veya offers both as choices.
- **act:** otherwise, with the best action.

The model ranks actions and marks slot spans; it never selects a value from the user's data (see
`architecture.md`).

## Budgets on the phone

- Request: p99 ≤ 3 ms on a Pixel 7 CPU (LiteRT, int8), including scoring against 1,000 cached actions.
- Action card: ≤ 20 ms each, done once when an app is installed or updated.
- All files together ≤ 8 MB. No allocation per request beyond the interpreter's buffers and one score array.

## How the app uses it

The model ranks; Veya decides. Veya runs its exact phrase rules first and keeps their answer when they match.
The model is consulted when no rule matches or several tie, and its action is used only above the calibrated
threshold. Slot spans the model finds go through Veya's own parsers (times, durations, numbers, names) before
anything runs. The personal layer adds the user's corrected requests as extra embeddings per action, stored by
Veya, never sent anywhere.

## Versioning

Any change to inputs, outputs, card format, normalisation or label rules is a new contract version. A release
names its contract version; Veya names the versions it accepts.
