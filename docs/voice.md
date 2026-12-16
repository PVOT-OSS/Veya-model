<!--
SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
SPDX-License-Identifier: Apache-2.0
-->

# Veya's voice

Veya speaks through whatever text-to-speech engine the phone has: decent on some phones, a machine
reading a list on others, and flat everywhere. This is our own voice: small enough to sit next to
the understanding model, and expressive, so it sounds like it means what it says.

## What makes speech sound human

From the speech-science and synthesis literature (sources at the end):

- **Shape, not level.** Expression lives in the contour inside a phrase: which word carries the
  accent, whether the phrase ends rising or falling, local tempo (lengthening the focused word,
  hurrying function words), pauses and breaths, and voice quality (breathy, tense, the raised
  formants of a smile). Shifting a whole phrase's pitch or rate keeps the wrong contour and adds
  artefacts. **That is why bending the system voice per phrase sounded bad, and why expression has
  to be generated, never post-processed.**
- **Arousal moves together.** Pitch level, range, rate and loudness rise and fall as one; which
  feeling is heard comes from context and voice quality.
- **Questions don't all rise.** Yes/no questions mostly end in a low rise; wh-questions ("Which Sam
  do you mean?") mostly fall. A rising wh-question means "say that again".
- **Focus is the cheapest big win.** Accent the new information ("Timer set for **ten** minutes",
  "Which **Sam**?") and deaccent the rest.
- **A tool, not a friend.** Users of a task assistant want it warm, clear and efficient. A smiling
  voice raises trust. Fillers ("um") make it sound less competent; a breath or a turn-initial "hmm"
  before a slow answer is fine. A voice far more human than the assistant's skills sets
  expectations it then breaks.
- **Context is what's left.** Single synthesised sentences are now rated as human as recordings;
  in conversation, listeners still prefer people, because the prosody doesn't fit the moment. Veya
  knows the moment exactly (what kind of reply this is, what's new in it), which is what small
  models lack.

## Targets

| | Target |
| --- | --- |
| Size | 4–8 MB int8, the whole voice |
| Speed | ≥ 20× real time on one phone core |
| First sound | ≤ 150 ms after the reply is known, streamed |
| Naturalness | Mean opinion score ≥ 4.2 on our speaker, close to the recordings |
| Expression | Listeners tell confirmation, question, apology and greeting apart from audio alone, in context |
| Data | Only `train` sources in `data/sources.toml` and our own recordings; no model outputs from anyone |

Single-speaker voices of about 7 M parameters (≈ 8 MB int8) have reached mean opinion score ≈ 4.4
against 4.7 for the recordings, at 0.03 real-time factor on a laptop CPU (arXiv 2210.15975), so the
target is in reach.

## Design

```
reply ──► Veya's brain ──► control: act, style, intensity, focus words, pauses, breaths
              │
              ▼
          front end ──► phonemes ──► acoustic model ──► vocoder ──► audio
          (normalise,     (lexicon +     (durations,      (spectrum →
           spell out)      tiny G2P)      pitch, energy,    waveform)
                                          mel frames)
```

**The brain decides; the voice performs.** Large conversational models infer expression from the
whole dialogue. Veya doesn't need to: for each reply it emits a small control record:

- `act`: answer, confirmation, wh-question, yes/no question, apology, greeting, small talk, waiting
- `style` and `intensity`: neutral, warm, soft, bright, calm; 0–1
- focus: the index of the word that carries new information (the value, the name)
- pause and breath marks, at sentence and clause boundaries

**Front end** (Kotlin at runtime, Python for training, shared golden test vectors). Normalises
numbers, units, times and dates with Veya's existing parsers. Converts to **phonemes**: a model this
small can't learn English spelling. Our own pronunciation lexicon, grown from our recordings and
Veya's vocabulary, plus a small (< 1 M) learned model for words outside it.

**Acoustic model** (3–5 M parameters), non-autoregressive, convolutional with depthwise-separable
blocks (arXiv 2102.04040, 2305.13905):

1. Phoneme encoder, plus embeddings for act, style and focus.
2. Alignment learned jointly by monotonic alignment search (`veya_model/voice/align.py`).
3. Predictors for duration (a mixture density, so durations vary instead of averaging), pitch and
   energy, conditioned on the control record.
4. **One style vector per utterance**, sampled by a tiny flow model conditioned on text and act, so
   two readings of a sentence differ naturally, as people's do (arXiv 2306.07691).
5. Nonverbal tokens (breath, short laugh, "hmm") in the phoneme set, learned from tagged recordings.
6. Convolutional decoder to mel frames.

**Vocoder** (1–2.5 M parameters): multi-band inverse-STFT. It predicts the magnitude and phase of a
short-time Fourier transform at frame rate, with no upsampling stack (arXiv 2306.00814, 2210.15975).
Trained with spectral and adversarial losses. If 20× real time on one core is out of reach, the
fallback is a pitch-driven source-filter vocoder of under 1 M parameters (arXiv 2405.21069).

**Training**: two stages, then joint fine-tuning of the vocoder on predicted features, so the two
halves agree.

**Quantisation** (the vocoder is the fragile part): per-channel int8 weights, vocoder activations
in fp16, quantisation-aware training for the vocoder, output layers kept at higher precision.
Per-tensor activation quantisation is avoided because it audibly wrecks vocoders (arXiv 2609.28974,
2506.03515). Speed is measured on the phone, because int8 isn't automatically faster.

**Runtime**: LiteRT, like the understanding model. Encoder and predictors per sentence, then
decoder and vocoder in 0.3–0.5 s chunks with a few frames of overlap. Output loudness drives the
orb's speaking state.

## Expression by dialogue act

Starting targets, tuned against our recordings:

| Act | Contour | Tempo and pauses | Quality |
| --- | --- | --- | --- |
| Confirmation | Accent on the value, firm fall | Slightly brisk; lengthen the value | Smile, clear numbers |
| Wh-question | Accent on what's asked, fall | Neutral | Light, engaged |
| Yes/no question | Low rise on the last content word | Slight final lengthening | Modal |
| Apology or failure | Narrower and lower, gentle fall; accent on "couldn't" or the object | Slower; pause after "Sorry," | Softer, slightly breathy; brief |
| Greeting | High start, rise-fall on "Hi", then a falling question | Brisk, short pause after "Hi!" | Bright, smiling |
| Small talk | Widest range, varied accents | More tempo variation; a breath is fine | Smile, relaxed |
| Waiting ("Let me check…") | Level, slightly rising | Pause before the content | Soft onset |

Two more rules: never mimic the user's pitch, but lightly follow their pace and loudness; and no
fillers inside answers.

## Data

Almost every expressive or conversational English speech corpus is non-commercial or research-only,
so expression comes from **our own recordings**. Public, licence-clean read speech builds the
pipeline and a base:

| Set | Licence | Use |
| --- | --- | --- |
| LJSpeech 1.1 (24 h, one speaker) | Public domain | Build and prove the pipeline |
| LibriTTS-R (≈ 585 h, multi-speaker, restored) | CC BY 4.0 | Optional base pre-training (attribution) |
| Our speaker | Ours, under the agreement below | The shipped voice and every style |

No checkpoint trained by someone else is a starting point, and no audio generated by another
system is ever training data.

**Recording plan** for one speaker (about 15–30 h of finished audio):

- A **base of 10–20 h** neutral-conversational speech, the way they'd talk to a friend helping
  out, not reading.
- **Styles of 0.5–2 h each**: warm, soft/apologetic, bright greeting, curious (yes/no and wh-questions
  recorded separately), calm/serious for errors and alarms, relaxed small talk with tagged breaths,
  "hmm"s and soft laughs.
- **Emphasis passes**: the same sentence with focus on different words.
- **Improvised dialogues** with a partner playing the user, for turn-taking and natural pauses, as
  well as read lines.
- Content: every reply Veya ships, with realistic values; numbers, times, dates, units and names;
  paragraphs of 30 s or more for context; our own or public-domain text only.
- Script mix: about 70% statements, 15% questions (rising and falling), 15% exclamations and short
  phrases; utterances of 2–15 s.
- Session: 48 kHz / 24-bit mono, noise floor below −70 dB, the same microphone and distance
  throughout, a match line repeated each page, 2–3 h a day.
- Labels: dialogue act, style, focus word, breaths, laughs and fillers marked precisely.

**Speaker agreement** (to be reviewed by counsel):
- Assignment of the recordings.
- Informed consent to a synthetic voice, including that open model weights can't be recalled once
  published.
- Scope, territory and duration.
- Prohibited uses (impersonating the speaker, political or sexual content).
- Compensation, credit or anonymity.
- A recorded spoken consent statement.

## Measuring

- **In context, not isolated**: A/B the same Veya turn (with the turns before it) against our
  speaker's recording and against the system voice.
- **Act recognisability**: listeners pick confirmation, question, apology or greeting from audio
  alone.
- **Intelligibility**: listeners type what they heard, scored by word error rate. Numbers get their
  own set.
- **Naturalness**: mean opinion score on fixed sentences.
- Size, real-time factor and first-sound latency on the Pixel 10a with Veya's benchmark module.

## Disclosure

Veya says it's an assistant and never imitates a real person. Audio that leaves the phone (shared or
exported) carries a machine-readable synthetic-speech mark, as the EU AI Act asks of generated audio.

## Compute

This machine (CPU) does all data work: segmentation, quality checks, phonemes, alignment, mel,
pitch and energy, evaluation, export and quantisation. It can also train the acoustic model in
days. The vocoder and the joint fine-tune need a GPU: roughly 50–250 GPU-hours on a single
consumer card per voice. Everything is prepared on CPU first, so rented time goes only to training.

## Phases

1. Research and this design. ✔
2. Audio features: mel, pitch, energy, alignment search, with tests. ✔
3. Front end: normalisation (shared with Veya), pronunciation lexicon and G2P.
4. Acoustic model on LJSpeech, CPU; listen with a simple inverse-STFT before a vocoder exists.
5. Vocoder on a rented GPU; quantisation; speed on the phone.
6. In Veya: control records from replies, streaming, orb speaking state, "Veya's voice" as a choice.
7. Recordings: script, agreement, sessions. Then the styles, the listening tests, and our voice as
   the default.

## Sources

Speech science: Juslin & Laukka 2003 (Psychol. Bull. 129); Bänziger & Scherer 2005 (Speech Comm. 46);
Gobl & Ní Chasaide 2003 (Speech Comm. 40); Gussenhoven 2004; Hedberg, Sosa & Görgülü 2014
(doi:10.1515/cllt-2014-0020); Ward & Tsukahara 2000; Ponsot, Arias & Aucouturier 2018 (JASA);
Torre, Goslin & White 2020; Levitan et al. 2016; Székely et al. 2019, 2020; Kirkland et al. 2023;
Cohn & Zellou 2020; Wagner et al. 2019; Aylett, Cowan & Clark 2019; Clark et al. 2019
(arXiv 1901.06525); Moore 2016 (arXiv 1607.05174).
Synthesis: arXiv 2210.15975, 2306.07691, 2306.00814, 2102.04040, 2305.13905, 2311.11545, 2405.21069,
2506.03515, 2609.28974, 2303.01086, 2308.05725, 2505.23009, 2410.00037.
