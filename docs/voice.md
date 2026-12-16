<!--
SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
SPDX-License-Identifier: Apache-2.0
-->

# Veya's voice

Veya speaks with whatever text-to-speech engine the phone has. On a Pixel that's decent; on a
de-Googled phone it's often eSpeak, which sounds like a machine reading a list. Either way it says
"Your timer is set" and "Sorry, I couldn't find Sam" in the same flat tone.

This is our own voice: built here from papers, trained on data we may use, small enough to sit next to
the understanding model, and **expressive**: it sounds like it means what it says.

## Targets

| | Target |
| --- | --- |
| Size | 3–6 MB int8, the whole voice |
| Speed | ≥ 20× real time on one phone core (Pixel 7 class) |
| First sound | ≤ 150 ms after the reply is known, streamed sentence by sentence |
| Quality | Clearly preferred over eSpeak, close to the system voice, in our own listening tests |
| Expression | A listener can tell a question, a confirmation and an apology apart without the words |
| Data | Only what `data/sources.toml` lists as `train`; no model outputs from anyone |

## How it works

```
reply text ──► front end ──► acoustic model ──► vocoder ──► audio
 + kind of     (normalise,     (durations,        (spectrum
   reply        spell out)      pitch, energy,     → waveform)
                                 mel frames)
                    ▲                ▲
                    └── expression ──┘
```

**Front end** (Kotlin at runtime, Python for training, one set of golden test vectors). Turns "5 km",
"1:41 pm", "25 December" and "18%" into words. Veya already parses numbers, units, times and dates,
so most of this is reuse. Input to the model is characters first; a pronunciation layer comes when
characters stop being good enough.

**Acoustic model** (about 2–4 M parameters), non-autoregressive, after FastSpeech 2 and Glow-TTS:

1. A small text encoder (embedding, a few convolution blocks).
2. An aligner trained jointly with monotonic alignment search, so no outside forced aligner.
3. Predictors for each character's **duration, pitch and energy**. Training uses the real values;
   speaking uses the predictions, which we can bend.
4. A convolutional decoder to 80-band mel frames.

**Vocoder** (about 1 M parameters), after Vocos and iSTFTNet: a small convolutional network predicts
the magnitude and phase of a short-time Fourier transform, and an inverse FFT makes the waveform. No
upsampling stack, which makes it the cheapest neural vocoder known to run and to train. Trained with
spectral and adversarial losses.

Pitch tracking (YIN), mel features and alignment search are written here, with no audio libraries.

**Runtime**: both models as int8 LiteRT, like the understanding model, in Veya's speech module. Audio
is streamed per sentence; its loudness drives the orb's speaking state.

## Expression

Two layers, so expression doesn't wait for data nobody may use.

**1. Prosody rules (works with neutral data).** Because duration, pitch and energy are explicit, Veya
bends them per reply. It already knows each reply's kind:

| Reply | Shape |
| --- | --- |
| Answer | Neutral, falling at the end |
| Confirmation ("Timer set for 10 minutes.") | A little faster, firm fall |
| Question ("Which Sam?") | Rise on the last stressed word |
| Apology or failure | Slower, lower, softer, no sharp fall |
| Small talk | Wider pitch range, slightly slower |
| Number or name the user needs | A beat of extra length, a touch more energy |

These are curves, not presets: contour, range, rate and energy, each a small function over the
sentence. They're tested by measuring the output (a question must rise), not by ear alone.

**2. Learned styles (with our own recordings).** One consenting speaker records the script in four
styles: neutral, warm, brisk, apologetic. The model gains a style input; rules pick the style, curves
fine-tune it. Emotion is never inferred from the user's voice.

## Data

| Set | Licence | Use |
| --- | --- | --- |
| LJSpeech 1.1 (13,100 clips, 24 h, one speaker) | Public domain | Build and prove the pipeline, first voice |
| Our own recordings | Ours, under a written consent and rights agreement | The shipped voice and its styles |

Public emotional-speech sets are mostly research-only or non-commercial, so they stay out.

**Recording script** (for our speaker): about 3–5 hours. Phonetically balanced sentences, every reply
string Veya ships (with realistic values filled in), numbers, times, dates and units, names, questions
and apologies, each read in the four styles. 48 kHz mono, quiet room, one microphone, one session
setup throughout.

## Measuring

- **Listening tests**: blind A/B against eSpeak and the system voice; mean opinion score from people on
  the team, on fixed sentences.
- **Intelligibility**: listeners type what they heard; word error rate.
- **Expression**: listeners classify reply kind from audio alone; pitch contour checks in tests.
- **Speed and size**: measured on the Pixel 10a with Veya's benchmark module.

## Phases

1. This note, the source pin and the recording script.
2. Audio features here: mel, YIN pitch, energy, alignment search; tests.
3. Acoustic model on LJSpeech; Griffin–Lim to listen before a vocoder exists.
4. Vocoder; int8 export; speed on the phone.
5. In Veya: front end, streaming, prosody rules, orb speaking state, "Veya's voice" as a choice.
6. Our recordings: styles, listening tests, then Veya's voice as the default.

CPU is enough for phases 1–3. The vocoder trains much faster on a GPU; a day or two of a rented one
per voice is the plan.
