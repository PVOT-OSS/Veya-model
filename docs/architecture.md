<!--
SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
SPDX-License-Identifier: Apache-2.0
-->

# Architecture

Veya's understanding model is a **dual encoder**: one encoder for what the user said (the *request*), one for
what Veya can do (the *actions*). Both map into one embedding space, and the best action is the one whose
embedding is closest to the request's. The idea follows Contrastive Language Models (Kwok et al., 2026, notes in
`apps-skills/veya/veya-pvot/reference/research/clm.md`), scaled down to run on a phone.

## Why this shape

| Need | How the dual encoder meets it |
| --- | --- |
| Fast on every phone | Action embeddings are computed once and cached. A request costs one pass of a small encoder plus a few hundred dot products. |
| Any app, no Veya release | An app that declares a new action through the Veya SDK is embedded when it is installed. Veya understands it zero-shot, without retraining. |
| Phrasings no rule lists | The encoder learns meaning from examples, so "pls timer 10 min" lands next to "set a timer for 10 minutes". |
| Learns from the user, privately | A correction becomes one more cached example for the action it belongs to. No upload, and often no training at all. |
| Rules stay exact | Veya still runs its phrase rules first. The model ranks; Veya's parsers check every number, time and name before anything runs. |

## Parts

```
request ──► normaliser ──► request encoder ──► request embedding ─┐
                                    │                                ├─► cosine scores ─► best action (+ confidence)
                                    └─► slot tagger (BIO per token)  │
actions ──► action text ──► action encoder ──► cached embeddings ───┘
```

- **Request encoder.** A small multilingual transformer (target 3–8 MB at int8 together with the action
  encoder). Input: the normalised request, optionally with context tokens (time of day, the app in front,
  whether a connected app has unread items). Output: one L2-normalised embedding.
- **Action encoder.** The same backbone with its own projection head. Input: an *action card* (below).
  Output: one embedding, cached.
- **Slot tagger.** A token head on the request encoder that marks spans for the chosen action's slots
  (`subject`, `number`, `source`…). Veya's parsers then read the spans exactly.
- **needs_writer.** A one-number head on the request encoder: does the request ask for open-ended text (an
  answer, a joke, a recipe) that the optional writer could give, rather than a command?
- **Three outcomes.** The best action clearly wins: *act*. Two actions are close: *ask* which one (Veya shows them
  as choices). Nothing scores well: *don't act*, and say "I didn't catch that". `none` is not a card but one
  learned score that a card must beat, so a new card never competes with a catch-all. The temperature, `none`
  score, abstain threshold and clarify margin are calibrated and shipped with the model.
- **One file.** Both encoders ship in one LiteRT file with two signatures (`request`, `action`) that share the
  backbone's weights.

## Action cards

Every action is described as text, so built-in intents and third-party actions are encoded the same way:

```
action: command.timer
says: Set a timer
slots: subject (duration)
examples: set a timer for {subject} | {subject} timer | count down from {subject}
```

Veya builds every card with one builder (`ActionCards.kt`): built-in cards from the lexicon's `[card]` sections,
third-party cards from what an app declares through the SDK (name, slots with kinds, example requests with
`{slot}` placeholders). This repository mirrors the builder byte for byte (`cards.py`, Veya's golden files).
Cards never contain user data.

## Training (summary; details in `roadmap.md`)

The CLM recipe, in three stages, on licence-clean data only:

1. **Broad pairs.** Requests paired with the right action across many public intent datasets, so the space
   learns what requests mean.
2. **Hard negatives.** Look-alike wrong actions: intents Veya's own matcher finds confusable (call a number vs
   call a contact, open a settings page vs open an app) and near-miss slot values. This stage teaches the fine
   distinctions.
3. **Veya data with replay.** Sentences generated from the lexicon, mixed with stage-1 data so the model keeps
   its general knowledge.

## On the phone

- Built-in action embeddings ship with the model; SDK actions are embedded at install time and stored by Veya.
- Per request: normalise, encode, score against the cache, threshold, tag slots, hand the result to Veya's
  existing handlers. Budget: p99 ≤ 3 ms on a Pixel 7 CPU.
- **Personal layer.** When the user picks the right action after a miss, Veya stores that request's embedding
  as an extra example of the action (a nearest-neighbour memory, kilobytes). Overnight, while charging, it may
  also refit a tiny per-user adjustment with replay of base examples, kept only if it passes the personal exam
  and Veya's fixed regression set.

## The model chooses actions, never values

The model decides *what* to do and *where* the details are in the request. It never chooses a value from the
user's data: which phone number, which time, which address. Those come from Veya's context engine with their
source and date, and Veya's parsers check them. When the data offers two believable values (a number corrected
later in a thread, a meeting moved in chat, two contacts in the same trade), Veya prefers the newest source,
says which one it used, and asks when two fit equally. Drafts show where each value came from, and the user
always presses the last button. PhoneBench (arXiv 2611.41383) found that phone agents fail mostly here, picking
the outdated or look-alike value, even when they operate the apps correctly.

## What this is not

- Not a chatbot and not a text generator. Writing (summaries, drafts) is the separate optional writer model.
- Not CLM's weights: their 8B backbone is far too large for phones, and their hard negatives were generated
  with a model our data policy does not allow. We use the method, with our own encoder and data.
