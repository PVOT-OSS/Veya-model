<!--
SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
SPDX-License-Identifier: Apache-2.0
-->

# The matcher: Veya's phrase rules in Python

`veya_model/matcher.py` decides, for any sentence, what Veya's phrase rules do with it: one intent and
its slots, an ambiguity, or nothing. Every generated training sentence is checked by it, so a label can
only be what Veya itself would answer. It mirrors these Kotlin files at the Veya commit in `veya.toml`:

| Veya | What is mirrored |
| --- | --- |
| `understanding/…/Lexicon.kt` | `expand()`: `<list>` → alternation of its words, longest first, escaped; `{slot}` → `(?<slot>.+?)`; `{slot=regex}` → named group around the expanded regex; slot and list detection; `[words]`, `[values]` and platform day/month names share one table |
| `understanding/…/Requirements.kt` | words a phrase cannot match without, checked before its regex |
| `intent-engine/…/Utterance.kt` | lowercase, `’` → `'`, wake words only at the start, fillers anywhere (word-bounded, optional comma), whitespace collapsed, punctuation trimmed at the edges |
| `intent-engine/…/PatternMatcher.kt` | the whole normalised text must match; per intent the highest-confidence phrase, the earlier on ties; slot values trimmed, empty ones dropped |
| `intent-engine/…/IntentEngine.kt` | accept at ≥ 0.6; ambiguous when another intent is within 0.1 of the best; confidences and margins as 32-bit floats; ties ordered by handler registration (`app/…/AssistantModule.kt`: device handlers, capability commands, context handlers, phone search, quick replies) |
| `SettingsPage.kt`, `PhoneSearchHandler.kt` | `<pages>` is every settings page's words, `<scopes>` every `search.source.<place>` list's words (apps, settings, contacts, calendar, connected), both built from the lexicon |
| `VocabularyPhrases.kt` (`VocabularyHandler`, `SummarizeContextHandler`) | `<types>`/`<flags>` are supplied at runtime (`lists=`); intents whose lists are missing are skipped; the messages phrases join only when a type is a message word |
| `AppCapabilityHandler.kt`, `AppShortcutHandler.kt` | `actions.intent.*` and `app.shortcut` read `<capability.app>`, `<capability.inventory.feature>`, `<shortcut.app>` and `<shortcut.label>`, filled from the installed apps at runtime; without them (the default, and in the generated data) the intents are skipped, and their cards are app cards, not built-in ones |
| `FollowUps.kt` | not mirrored: `follow.up` only changes the action Veya just ran, so like `command.app` it is a helper, never resolved alone |
| `EmailCommand.kt` | two handlers on compose.email's phrases: `compose.email` (a contact's name) and `compose.email.address` (a typed address, or a number, which it answers with how to text it) |

```python
from veya_model.matcher import english

m = english()                                   # the committed en.lex snapshot
m.resolve("Hey Veya, set a timer for 10 minutes").match.slots   # {'subject': '10 minutes'}
m.resolve("open wifi").kind                     # 'ambiguous': settings.open 0.8 vs app.open 0.8
english(lists={"types": ["notes"], "flags": ["unread"]})        # with an app's vocabulary
```

`english(intents=…)` limits the matcher to a set of handlers (Veya's tests build engines from
`DEVICE_INTENTS`, `CAPABILITY_INTENTS`, `CONTEXT_INTENTS`, `SEARCH_INTENTS`, `REPLY_INTENTS`),
`fillers=False` normalises like an engine built without fillers, and `checks=False` turns off the
mirrored handler checks below.

`compose.email.address` is not a lexicon section: it is Veya's second email handler, registered on
compose.email's phrases (`SHARED_PHRASES`). The matcher resolves it under its own id, as Veya does, so
generated data labels emails to typed addresses `compose.email.address`. `compose.reply` uses no
runtime list: Veya registers it whether or not an app is connected.

## Handler-level checks

Phrases are Veya's first word, not its last: some handlers look at what a phrase captured and decline.
A declined match drops out before the ambiguity check, so it can also turn an ambiguity into a clear
answer. `HANDLER_CHECKS` in the module lists them:

| Intent | Veya declines when | Mirrored here |
| --- | --- | --- |
| `math.calculate` | the text or subject has no digit, operator symbol or operator word; the subject does not evaluate; or it is a bare number from the 0.7 catch-all phrase | the first part (`Arithmetic.mightBe`), not evaluation |
| `math.convert` | the source is not an amount and a unit (or a unit), or the target not a unit of the same kind | yes (`units.py`) |
| `date.until`, `date.which` | the subject is not a date | no |
| `calendar.day` | a subject is present and is not a day | no |
| `command.call.contact`, `command.text.contact` | the subject starts with a digit or `+` | yes |
| `command.event` | a subject is present and has no time to split off | no |
| `context.vocabulary(.messages)`, `summary.context(.messages)` | no type, flag or subject was captured; the first matching phrase wins; the messages phrases join only when a type is a message word and then answer as the handler's own id | yes (the label stays the phrase's own intent) |
| `summary.text` | never declines; the first matching phrase wins (all are 0.8, so this equals the most confident) | yes |
| `compose.message` | `to` starts with a digit or `+` (left to `command.text`'s draft phrase) | yes |
| `compose.email` | `to` is a typed address, or starts with a digit or `+` | yes |
| `compose.email.address` | `to` is missing, or starts with neither an address (`Addresses.starts`) nor a digit or `+` | yes |
| `context.signals` | never declines; the first matching phrase wins | yes |
| `writer.answer`, `me.*`, `talk.compliment`, `talk.complaint` | never decline (`me.relation.save` checks a card field's value only when it runs) | nothing to mirror |
| `search.phone`, `compose.reply` | never decline; a request without a query or recipient matches and Veya asks for it | nothing to mirror |

Not a decline but worth knowing: commands with a required `subject` still match without one, and Veya
asks for it (`MissingParameter`); `command.app` is not an intent but splits "… in <app>" off a
command's subject when it runs. Email and draft handlers drop what ends a recipient without being part
of it ("Email Sam, about lunch" → `to` = `sam`); the matcher does the same to `to` and its span. Veya
then restores the typed capitals and fillers of names, bodies and pasted text from the raw request
(`Utterance.original`); labels here stay on the normalised text the model reads. `closeness()` only
feeds Veya's "did you mean" suggestions after nothing matched (`IntentEngine.suggest`), never a
resolution, so it is not mirrored.

For sentences that depend on an unmirrored check, `resolve(text, veto={...})` drops the named intents,
as `tests/test_routing.py` does with a reason per row. The sentence generator (step 2 of the roadmap)
uses slot values that pass these checks; real value generators (step 3) must keep doing so.

## Where Python could still differ from Veya

- **Regex engine.** Patterns are translated from Java syntax to Python's `re` (`javaregex.py`):
  named groups, `\p{L}`/`\p{N}` (built from `unicodedata`; Unicode 15.0 in both Python 3.12 and
  Java 21), Java's ASCII `\p{Punct}`, `.` without Java's line terminators, ASCII `\d \s \w \b`.
  Constructs that cannot be mirrored are refused, never guessed. Both engines backtrack in the same
  order, so lazy slot boundaries agree.
- **JVM versus phone.** These are the JVM's semantics, which Veya's unit tests use. On Android, ICU's
  regex makes `\b \d \s \w` Unicode-aware and `\p{Punct}` Unicode punctuation (without `$+<=>^`|~`).
  Only non-ASCII or symbol-edged input can differ.
- **Lowercasing and lengths.** Python's `str.lower()` and Kotlin's `lowercase()` (root locale) agree
  outside a few special cases; list words are sorted by UTF-16 length like Kotlin's `String.length`.
- **Platform names.** Day and month names are java.time's English names, fixed here; other languages
  will need theirs when their lexicons arrive.

How this was checked: Veya's own tests (`LexiconTest`, `UtteranceTest`, `IntentEngineTest`,
`DeviceHandlersTest`, `CapabilityCommandsTest`, `ContextHandlersTest`, `PhoneSearchTest`,
`SummaryHandlersTest`, `QuickReplyHandlerTest`) are ported in
`tests/test_matcher.py` and `tests/test_routing.py`, each row citing its source, and the regex
semantics in `tests/test_javaregex.py` were confirmed against `java.util.regex` on JDK 21.

## Sentences the generator drops, and why

`python3 -m veya_model.expand` prints, per intent, how many sentences it kept and why it dropped the
rest. A drop is never a bug in the data: it is a sentence Veya would not resolve to that phrase's intent
and slots. The recurring causes at the pinned commit:

- **Unmirrored checks** (conservative: the sentence is dropped, never mislabelled). `math.convert`
  sentences like "what's 212 f to celsius" are also a 0.95 `math.calculate` match that Veya declines
  because it doesn't evaluate; `date.today` "what day is it" is also `date.which` with subject "it",
  which isn't a date.
- **Phrases that overlap in Veya's lexicon** (listed for the maintainer in the sync reports): "schedule …"
  is both `calendar.day` and `command.event` until Veya's unmirrored event check splits off a time. (Since
  Veya f28887c, "start …" opens an app only at 0.7, "call someone" and "phone battery" are not contacts,
  and "email about lunch to say hi" keeps "say hi" as the text.)
- **A more confident phrase of the same intent captures more.** `search.phone`'s 0.75
  "…( in my apps)?" ending is always taken by the 0.85 phrase, which reads "apps" as a place; "record a
  voice memo" puts "memo" in `command.audio`'s subject.
- **Phrases a handler can't answer.** `compose.email.address` is generated only from phrases with `{to}`
  (`NEEDS_SLOT` in `expand.py`); without a typed address the email is `compose.email`'s.
- **Fillers inside a phrase.** "what commands can you use" loses "can you" to normalisation and then
  matches no `talk.help` phrase.
