<!--
SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
SPDX-License-Identifier: Apache-2.0
-->

# Roadmap

Each phase is useful on its own; Veya keeps working with its phrase rules whether or not a phase lands.
Effort estimates are from the research note and are rough.

| Phase | Outcome | Veya milestone | Effort |
| --- | --- | --- | --- |
| **0. Foundations** | Repository, data policy, contract, lexicon reader, pinned lexicon sync, Python matcher and expander | — | done |
| **1. Data pipeline** | Labelled sentences (intent + BIO slots) from the lexicon; **action cards** for every intent; **request–action pairs**; **hard negatives** from confusable intents and near-miss slot values; MASSIVE/CLINC150/SNIPS mapped to Veya's actions or `none`; splits with **held-out actions**; data card (`python3 -m veya_model.build`, `data-card.md`) | M3 | built; BIO tags and slots for public data open |
| **2. Dual encoder** | Request and action encoders (3–8 MB int8 together) trained in three stages (below); slot tagger; calibrated abstention; LiteRT export; benchmark on Pixel 7–10 | M3 | CPU prototype (`docs/results/2026-12-prototype.md`) and phase 2.1 (`docs/results/2026-12-phase-2.1.md`): Veya's cards, `none` as a score, distillation, needs_writer, one 4.1 MB LiteRT file; unseen actions 30.8 % (gate 80 %) and one regression miss still fail. Phase 2.2 (`docs/results/2026-12-phase-2.2.md`): root cause found (the teacher's card target, untaught words, leave-out → `none`); 245/245 regression, unseen 53.2 %, but seen top-1 92.4 % and forgetting 1.34 now fail. Phase 2.3 (`docs/results/2026-12-phase-2.3.md`): unseen actions pass (85.9 %); trained on all actions (0.2.3) seen top-1 94.4 % (95.5 % like for like with 2.1's 96.4 %), 1 regression miss; seen top-1, forgetting (1.6) and asking still fail; battery phrases need the lexicon sync to Veya 7816870. Phase 2.4 (`docs/results/2026-12-phase-2.4.md`): synced to Veya 33275a5 (52 cards), small talk trained as its cards, the model asks where Veya asks (83 % at margin 0.1, contract 0.5), battery idioms right, forgetting passes; seen top-1 (93.7 %) and unseen actions (68–74 %, the new cards sit next to the held-out ones) fail; 0.2.4 exported. Phase 2.5 (`docs/results/2026-12-phase-2.5.md`): synced to Veya a36f0f7; unseen actions pass again (84.7 %, card view 0.5), asks 91 %, 0 regression misses, `correction_recall` exported; seen top-1 (93.2 %) and CLINC `oos` abstention (97.8 %, gate 98 %) fail; 0.2.5 exported. 0.2.6 (`docs/results/2026-12-0.2.6.md`): directions are map requests, places and conversions composed from the lexicon, GPU training; requests for directions reach the map with the place whole, 9/12 slot checks, asks 82 %, `oos` 97.0 %, seen top-1 92.2 %; the fitted threshold (0.55–0.75) and margin (0.05–0.15) move between seeds; a conversion's target after the amount is still missed |
| **3. More actions** | Quick replies, search results and summary sentences as action cards scored by the same encoders; "needs the writer?" head; SDK action cards built on the phone | M4 | 3–4 weeks. Search by meaning (`docs/results/2026-12-search.md`): a check set and a search term; best 38 % top-1 against the teacher's 76 %, so it misses its bar and ships no `search_threshold`; conversions with five times the sentences read their target on 33 % of held-out requests (0.2.6: 18 %) |
| **4. Personal layer** | The user's corrected requests stored as extra embeddings per action (nearest neighbour); optional overnight refit of a tiny per-user adjustment with replay, kept only if it passes a personal exam and Veya's fixed regression set | M4 | 2–3 weeks |
| **5. Writer** | Fine-tune Qwen3-0.6B (Apache-2.0) for summaries, drafts and replies from licence-clean data and allowed teachers; LiteRT-LM export; quality and speed per phone | M6 | 2–3 weeks |
| **6. Delivery** | Encoder in the APK; writer as a Play AI pack (play flavour) and as a checksummed release for import (foss flavour) | M6–M8 | 1–2 weeks |

## Training recipe (phase 2)

After Contrastive Language Models (Kwok et al., 2026; `architecture.md`), at phone scale and on licence-clean
data only:

1. **Broad pairs.** Requests and their correct actions from every `train` source, with a bidirectional InfoNCE
   loss (each request pulled toward its action and away from the others in the batch). Learns what requests mean.
2. **Hard negatives.** A short stage adding look-alike wrong actions per request: confusable intents reported by
   the matcher, the same intent with the wrong slot kind, and paraphrases from allowed teachers. CLM found this
   works best as a refinement after stage 1, not from the start.
3. **Veya data with replay.** Sentences generated from the lexicon, mixed with stage-1 data (CLM used 40% replay)
   so general understanding isn't forgotten.

Distillation from an MIT teacher (mmBERT-small, multilingual-e5-small) may guide stages 1–2; the teachers are
never shipped.

## Evaluation gates

- Intent/slots: beat the phrase rules on held-out real phrasings with **zero regressions** on Veya's
  exact-command suite; calibration (ECE) and selective accuracy reported; out-of-scope recall on CLINC150.
- **Unseen actions:** some intents are held out of training entirely and given to the model only as action cards
  at test time. Their accuracy measures what a new SDK action from a third-party app will get on day one.
- **Hard negatives:** top-1 accuracy on each confusable pair the matcher reports, reported separately.
- **Forgetting:** stage-1 test accuracy must not drop by more than one point after stages 2 and 3.
- Task design for Veya's own end-to-end suite (from AndroidWorld and PhoneBench): template + typed seeded
  parameters, set-up, a check of the phone's real state, clean-up and a fixed clock; at least three seeds per task.
  - **Believable decoys:** an outdated or look-alike value next to the right one (a corrected number later in a
    thread, a moved meeting, two contacts in the same trade).
  - **Checkers that are themselves tested:** every checker must reject a set of near-miss wrong end states and
    accept the golden path twice in a row.
  - **Whole-state diff:** any change outside the task's target fails it.
  - **Consistency:** report pass^k (solved on every seed), not only pass@k.
- **Asking:** Veya must ask when two values or actions fit equally, and must not ask when one clearly fits; both
  rates reported.
- **Contamination:** n-gram overlap between training data and every test set (including held-out actions and
  real phrasings) is checked and reported for each split.
- **Writer (phase 5):** every number, time, name and address in a summary or draft must appear in its source.
- Every model: size and p50/p99 latency on Pixel 7, 8, 9, 10 and one mid-range phone.

## Open decisions

- Licence for released weights: Apache-2.0 or AGPL.
- Whether share-alike data may be used for training.
- Two build flavours (play / foss) and F-Droid at Veya 1.0.
