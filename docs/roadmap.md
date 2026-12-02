<!--
SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
SPDX-License-Identifier: Apache-2.0
-->

# Roadmap

Each phase is useful on its own; Veya keeps working with its phrase rules whether or not a phase lands.
Effort estimates are from the research note and are rough.

| Phase | Outcome | Veya milestone | Effort |
| --- | --- | --- | --- |
| **0. Foundations** | Repository, data policy, contract v0, lexicon reader, pinned lexicon sync | — | done in this commit series |
| **1. Data pipeline** | Generate labelled sentences (intent + BIO slots) from the lexicon's phrases and word lists; add MASSIVE/CLINC150/SNIPS with label mapping; splits, data card | M3 | 1–2 weeks |
| **2. Encoder + intent/slot heads** | Small multilingual encoder (3–8 MB int8) distilled from mmBERT-small; calibrated confidences; abstention; LiteRT export; benchmark on Pixel 7–10 | M3 | 2–3 weeks |
| **3. More heads** | Embeddings for on-device semantic search, quick-reply ranking, summary sentence scoring, "needs the writer?" | M4 | 3–4 weeks |
| **4. Personal layer** | Learns the user's phrasings and names on the phone overnight (charging, idle), from their own corrections; kept only if it passes a personal exam and Veya's fixed regression set | M4 | 2–3 weeks |
| **5. Writer** | Fine-tune Qwen3-0.6B (Apache-2.0) for summaries, drafts and replies from licence-clean data and allowed teachers; LiteRT-LM export; quality and speed per phone | M6 | 2–3 weeks |
| **6. Delivery** | Encoder in the APK; writer as a Play AI pack (play flavour) and as a checksummed release for import (foss flavour) | M6–M8 | 1–2 weeks |

## Evaluation gates

- Intent/slots: beat the phrase rules on held-out real phrasings with **zero regressions** on Veya's
  exact-command suite; calibration (ECE) and selective accuracy reported; out-of-scope recall on CLINC150.
- Every model: size and p50/p99 latency on Pixel 7, 8, 9, 10 and one mid-range phone.

## Open decisions

- Licence for released weights: Apache-2.0 or AGPL.
- Whether share-alike data may be used for training.
- Two build flavours (play / foss) and F-Droid at Veya 1.0.
