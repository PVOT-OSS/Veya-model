<!--
SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
SPDX-License-Identifier: Apache-2.0
-->

# Phase 2 prototype: dual encoder on CPU (2026-12-03)

The first trained request and action encoders, built to test the whole path from data to an int8 LiteRT file. It
was trained on one desktop CPU in about 75 minutes, with no GPU. The short version:

- It is accurate on actions it was trained on: **96.9 % top-1** on test, 99.8 % on Veya's own phrasings.
- Abstention works: it abstains on **98.8 %** of CLINC150's out-of-scope requests, with ECE 0.5 %.
- It forgets nothing from stage 1, and the int8 LiteRT files are 7.4 MB together, at 0.7 ms per request on this CPU.
- It **fails the unseen-action gate**: **2.8 %** top-1 on held-out actions. Seen cards and the `none` card absorb
  those requests. It also misses 26 of 229 sentences from Veya's own tests, so it is not ready to stand in for the
  phrase rules.

Nothing here is a release. `runs/` and `exports/` are gitignored, and the files can be rebuilt with the commands
below.

## How to reproduce

```sh
python3 -m veya_model.external fetch
python3 -m veya_model.build --seed 1 --card docs/data-card.md             # phase-1 data, seed 1
.venv/bin/python -m veya_model.train --seed 1 --out runs/proto              # run A (defaults)
.venv/bin/python -m veya_model.evaluate runs/proto
.venv/bin/python -m veya_model.export runs/proto --out exports/proto
# run B: stages 2–3 again from run A's stage-1 model
.venv/bin/python -m veya_model.train --seed 1 --out runs/proto-b --init runs/proto/stage1 \
    --stage1-steps 0 --stage2-steps 400 --stage3-steps 1000 --replay 0.5 --vary 0.6
```

Environment: Python 3.12.3, torch 2.14.1+cpu, tokenizers 0.23.3, litert-torch 0.10.0, ai-edge-quantizer 0.10.1,
ai-edge-litert 2.3.0, onnxruntime 1.32.0 (`requirements-train.txt`). The machine is an AMD Ryzen AI 9 HX PRO 370
(24 threads), 54 GB RAM, no GPU. Training used 8 threads, which was faster than 12 or 24 for a model this small.

## Model

| | |
| --- | --- |
| Backbone | Pre-norm transformer trained from scratch. 4 layers, width 192, 4 heads, feed-forward 768, tanh GELU, learned positions up to 128, mean pooling. Shared by both encoders. |
| Heads | Request projection 192→256, action projection 192→256, both L2-normalised. Slot tagger 192→27 BIO tags, one B/I pair for each of the 13 slot names on the cards, plus O. Learnable logit scale. |
| Tokenizer | Lower-case WordPiece, 8,000 pieces. Trained only on training requests, seen cards and stage-1 cards. Held-out cards were not used. |
| Parameters | 3,444,444 |
| Inputs | Requests are 64 tokens and cards 128, as `int32 [1, n]` (`docs/contract.md`). |

**Why train from scratch rather than distil from multilingual-e5-small.** The contract caps everything at 8 MB.
That allows about 3–4 M parameters per encoder at int8. e5-small has 118 M parameters and a 250 k-word vocabulary,
so its embedding table alone is several times the budget. A student would need its own small vocabulary either
way. On a CPU-only machine with an hour's budget, the teacher pass over every training request and card would
compete with training for the same cores. Distillation is the obvious next experiment, given the zero-shot result
below. The teacher would supply in-batch similarity targets, never shipped weights.

## Training (seed 1)

| Stage | Data | Steps × batch | LR | Time |
| --- | --- | --- | --- | --- |
| 1. Broad pairs | 25,973 public training requests (MASSIVE, CLINC150, SNIPS). Each is paired with a card for **its own data set's intent**: `says` = the label, examples = 1–6 other training requests of that label. That gives 212 cards. CLINC150 `oos` pairs with `none`. Labels with any row mapped to a held-out action are dropped (only CLINC150 `goodbye`). | 3,000 × 128, with 48 candidate cards per batch | 1e-3 | 37.9 min |
| 2. Hard negatives | Each batch is 64 rows from `negatives_train.jsonl` (18,065 confusable, 6,165 slot kind, 601 near miss) plus 64 Veya pairs. The candidates are all 42 seen cards plus the slot-kind look-alike cards. A pairwise term (weight 0.5) scores the right card against the look-alike. | 800 × 128 | 3e-4 | 10.5 min |
| 3. Veya data + replay | `train.jsonl`, 28,414 rows (lexicon and mapped public data), scored against the 42 seen cards. 30 % of cards have their examples subsampled. 40 % of batches replay stage 1. | 2,500 × 128 | 3e-4 | 25.9 min |

- **Loss:** bidirectional InfoNCE. Request→card is a cross-entropy over the candidate cards. Card→request averages
  over all of a card's requests in the batch, because many requests share a card. The slot tagger adds a BIO
  cross-entropy (weight 0.5) on rows with slot spans, which in practice means Veya's lexicon rows.
- **Sampling:** rows are drawn ∝ √(rows of their action), so `none` (21 k rows) doesn't swamp actions with ten.
- **Other settings:** AdamW (weight decay 0.01), linear warm-up (200 steps) then cosine decay, gradient clip 1.0,
  dropout 0.1.
- **Wall time:** 74 min in all, including tokenizer training and data loading.

## Results (run A, `runs/proto`)

Candidates are always all 46 cards, held-out ones included, as on the phone. Temperature, abstain threshold and
clarify margin were fitted on validation only, then applied to test.

### Against the roadmap's gates

| Gate | Result | Met? |
| --- | --- | --- |
| Top-1 on test (7,139 rows) | **96.90 %**; in-scope rows only 94.89 %. By source: Veya lexicon 99.80, CLINC150 97.32, MASSIVE 95.18, SNIPS 97.95 | — (no target set) |
| Unseen actions (test_unseen, 459 rows, 4 actions) | **2.83 %** top-1. command.video 10.0, compose.reply 5.0, date.until 0.0, talk.goodbye 0.6 | **no** |
| Hard negatives, test | right card beats the look-alike: confusable **99.93 %** (4,123), slot kind **99.32 %** (1,175), near miss **76.47 %** (102) | partly |
| Hard negatives, test_unseen | confusable 86.18 % (304), slot kind 90.24 % (297) | no |
| Out of scope | `none` rows abstained: **99.25 %** on test. CLINC150 `oos` (834 rows): **98.80 %** abstained, 1.20 % acted on wrongly | yes |
| Calibration | T = 0.0401. ECE **0.53 %** on test (0.58 % on validation). On test_unseen 75.6 %: it is confidently wrong there | seen: yes; unseen: no |
| Selective top-1 (test) | 99.05 % at 90 % coverage, 99.40 % at 80 %, 99.61 % at 50 % | — |
| Forgetting (stage-1 task: 6,647 public test requests against their own 212 intent cards) | after stage 1 70.80 %, after stage 3 70.78 %: **0.02 points** lost | yes (≤ 1 point) |
| Regression: 229 sentences from Veya's own tests (`tests/test_routing.py`), against what those tests expect | **88.65 %** (26 misses; 12 of the 229 rows are held-out actions) | **no** (gate: zero regressions) |
| Slots (356 Veya test rows with slots) | exact span F1 **95.65 %** (P 95.56, R 95.74) | — |

**Outcomes with the fitted policy.** The abstain threshold is 0.90 and the clarify margin 0.00, so the policy
never asks. On test:

| | Share of rows |
| --- | --- |
| Acted, right | 17.83 % |
| Acted, wrong | 0.62 % |
| Abstained | 81.55 % (most test rows are `none`) |
| Precision when acting | 96.66 % |
| Real requests abstained on | 9.52 % |

The utility used to choose the threshold and margin is in `calibration.py`: right act +1, wrong act −2, right ask
+0.5, wrong ask −0.5, right abstain +1, abstain on a real request −0.25. A margin above 0 never paid off on
validation, so "ask" is unused. The clarify rule needs a validation set with real two-way ambiguities (the
matcher's `ambiguous` resolutions) before its margin means anything.

**Regression misses that are not held-out actions:**

- "42" → talk.greeting
- "what day is it" → date.which
- "when is my dentist appointment" → date.which
- "heyyy veya" → none
- "start maps" → command.audio
- "add a contact" → command.event
- "email from sam" → compose.email
- "emal sam lee" → search.phone
- "search for dinner" → search.phone
- "find my notes" / "search notes for eggs" / "find milk in my notes" → context.vocabulary (Veya expects search.phone)
- "look up the weather" → none
- "sumarize" → summary.text
- "summarize my unread messages" → summary.context (Veya expects summary.text)

In Veya the phrase rules run first, so none of these would change what Veya does today. The model alone isn't a
drop-in replacement.

### Why unseen actions fail

`test_unseen` scored with the same model, restricting the candidates in different ways:

| Candidates | Run A, final | Run A after stage 1 only | Run B |
| --- | --- | --- | --- |
| All 46 cards | 2.8 % | 22.9 % | 8.5 % |
| All but `none` | 19.6 % | 22.9 % | 21.1 % |
| Only the 4 held-out cards + `none` | 75.4 % | 57.7 % | 73.4 % |

- **The encoder can read a new card.** Among the held-out cards alone it picks the right one 75 % of the time;
  command.video reaches 95 %.
- **It cannot beat the cards it was trained on.** Stages 2–3 teach 42 fixed cards, and `none` sits on 21 k rows
  covering everything else, so a new request lands on the nearest trained card or on `none`. After stage 1, with
  212 varied cards and no Veya cards, zero-shot top-1 is 22.9 %. Stage 3 reduces it to 2.8 % while raising seen
  accuracy.
- **Run B** (shorter stages 2–3, replay 0.5, more example subsampling) lands between the two: 8.5 % unseen and
  95.24 % test top-1. Its other results: forgetting −0.18 points, regression 88.21 %, slot F1 91.67 %.

### Contamination caveat

Veya-lexicon test rows reach 99.8 % top-1, but the data card shows that 26.9 % of them are fully covered by
training 4-grams. Neighbouring templates differ only in optional words. Treat lexicon accuracy as an upper bound.
Public test rows overlap far less (8.9 % covered at n = 4) and are the better measure of real phrasings.

## Export (`exports/proto`)

LiteRT conversion works on CPU with litert-torch 0.10.0, followed by ai-edge-quantizer's `dynamic_wi8_afp32`
recipe (int8 weights, float activations). The files carry the contract's tensor names: `input_ids` and
`attention_mask` int32 `[1, 64]` or `[1, 128]` in; `embedding [1, 256]` and `slot_logits [1, 64, 27]` out. ONNX is
exported as well, as a fallback and for comparison.

| File | Size | Test top-1 (all 7,139 rows) | Min. cosine to PyTorch |
| --- | --- | --- | --- |
| `veya-request-0.1.0-proto.tflite` (int8) | 3.69 MB | 96.96 % (with the int8 action file) | 0.99988 |
| `veya-action-0.1.0-proto.tflite` (int8) | 3.74 MB | | 0.99997 |
| float .tflite, request / action | 13.6 MB each | 96.90 % | 1.0 |
| ONNX int8 (onnxruntime dynamic), request / action | 3.49 MB each | 96.95 % | 0.99954 / 0.9999 |

The release files from the contract total **7.75 MB** (≤ 8 MB): both int8 .tflite files, `tokenizer.json`
(172 kB), `actions.json` with embeddings (148 kB), `labels.json` and `SHA256SUMS`. Int8 costs no accuracy.

**Latency on this desktop CPU, one thread.** A request is the request encoder plus scoring 1,000 cached actions
plus argmax; p50 / p99 over 2,000 runs.

| | p50 | p99 |
| --- | --- | --- |
| LiteRT int8, request | **0.69 ms** | **0.71 ms** |
| LiteRT float, request | 1.90 ms | 2.08 ms |
| ONNX int8, request | 0.91 ms | 0.94 ms |
| LiteRT int8, one action card (128 tokens) | 1.56 ms | 1.60 ms |

This is not a phone. A Pixel 7 core is several times slower than this Zen 5 core, so the p99 ≤ 3 ms budget still
has to be measured there.

**What export still lacks:**

- **One shared backbone.** Each .tflite carries its own copy of the backbone (3.4 M parameters). One file with two
  signatures would roughly halve the size, but litert-torch 0.10 converts one module per call. That needs
  `litert_torch.signature` with two entry points, or a single-model build.
- **Full int8.** Activations are float (dynamic range). The `static_wi8_ai8` recipe needs a calibration set and was
  not tried.
- **The `needs_writer` output.** It is in the contract but not trained; there is no labelled data yet (phase 3).
- **GELU.** litert-torch 0.10 rejects `F.gelu` in both forms (it lowers to `vhlo.fma`). The model therefore
  spells out the tanh form, which converts. The model was trained that way, so export doesn't change it.
- **A Kotlin tokenizer.** The app needs one that reproduces this WordPiece `tokenizer.json` exactly, with a shared
  test.

## What to do next

1. **Unseen actions, the main gap.**
   - Keep `none` out of the softmax: train it as "every card's score below a margin" and abstain on a low top
     score. Then a new card isn't competing with a 21 k-row catch-all.
   - In stage 3, keep many varied cards in every batch: public intent cards beside Veya's, and per-batch synthetic
     cards made by renaming and re-describing Veya actions from their own examples. Then the 42 cards stop being
     class labels the model memorises.
   - Distil from multilingual-e5-small (MIT, offline only) in stages 1–2, matching in-batch similarities.
   - Measure each change on test_unseen with all cards as candidates.
2. **Regression.** Add `tests/test_routing.py`'s sentences and the matcher's own exact phrases as a fixed, weighted
   training component (not test rows). Report "rules first, then model" as the system number, which has no
   regressions by construction, beside the model alone.
3. **Clarify margin.** Build a validation set from the matcher's `ambiguous` resolutions so the ask rule can be
   fitted.
4. **Near misses** (76 %) need the per-kind value generator (roadmap step 3) for more and better near-miss rows.
5. **Export.** Try one .tflite with two signatures, static int8, and a calibration subset. Benchmark on a Pixel
   7–10 and a mid-range phone with the LiteRT benchmark tool.
6. **Robustness of the numbers.** Train seeds 2 and 3 and report the spread. This report has one seed per run.
