# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Veya's own unit tests of phrase expansion, normalisation and resolution, ported one to one.

Sources (Veya, at the commit in veya.toml):
  L = understanding/src/test/kotlin/org/prauga/assistant/understanding/LexiconTest.kt
  U = intent-engine/src/test/kotlin/org/prauga/assistant/intent/UtteranceTest.kt
  E = intent-engine/src/test/kotlin/org/prauga/assistant/intent/IntentEngineTest.kt
"""

import unittest
from pathlib import Path

from veya_model.lexicon import load, parse
from veya_model.matcher import Matcher, english, f32

ROOT = Path(__file__).resolve().parent.parent


def matcher(text: str, **options) -> Matcher:
    return Matcher(parse(text), fillers=False, **options)


class ExpandTest(unittest.TestCase):
    def test_expands_lists_and_slots(self):  # L expandsListsAndSlots
        m = matcher(
            "[words light]\ntorch | flash light\n[intent torch.on]\n"
            "0.9 turn on (the )?<light>\n0.8 open {app}( please)?\n0.7 call {number=\\+?\\d[\\d ]+\\d}\n"
        )
        light, open_, call = m.phrases["torch.on"]
        self.assertTrue(light.compiled.fullmatch("turn on the flash light"))
        self.assertEqual(f32(0.9), light.confidence)
        self.assertEqual((), light.slots)
        self.assertEqual("maps", open_.compiled.fullmatch("open maps please").group("app"))
        self.assertEqual(("number",), call.slots)
        self.assertIsNone(call.compiled.fullmatch("call sam"))

    def test_runtime_lists_win_and_empty_lists_never_match(self):  # L runtimeListsWinAndEmptyListsNeverMatch
        text = "[intent x]\n0.9 show {type=<types>}( \\p{L}+)?"
        phrase = matcher(text, lists={"types": ["notes"]}).phrases["x"][0]
        self.assertTrue(phrase.compiled.fullmatch("show notes"))
        self.assertTrue(phrase.compiled.fullmatch("show notes today"))
        none = matcher(text, lists={"types": []}).phrases["x"][0]
        self.assertIsNone(none.compiled.fullmatch("show notes"))

    def test_intents_needing_unsupplied_runtime_lists_are_skipped(self):
        m = matcher("[intent x]\n0.9 show {type=<types>}\n[intent y]\n0.9 hi")
        self.assertEqual(["y"], m.intents)
        self.assertIn("x", m.skipped)

    def test_scopes_are_every_search_source_word(self):  # PhoneSearchHandler.scopes
        m = matcher(
            "[words search.source.apps]\napps\n[words search.source.contacts]\ncontacts | people\n"
            "[intent x]\n0.9 find {query=.+?} in {app=<scopes>}"
        )
        self.assertEqual(["apps", "contacts", "people"], m.lists["scopes"])
        self.assertEqual({"query": "sam", "app": "people"}, m.match("find sam in people", "x").slots)
        self.assertIsNone(m.match("find sam in spotify", "x"))

    def test_longest_words_first(self):
        m = matcher("[words w]\nmode | airplane mode | airplane\n[intent x]\n0.9 {page=<w>}( on)?")
        self.assertIn(r"(?:airplane\ mode|airplane|mode)", m.phrases["x"][0].regex)

    def test_reads_what_a_phrase_cannot_match_without(self):  # L readsWhatAPhraseCannotMatchWithout
        m = matcher(
            "[words light]\ntorch | flashlight\n[intent x]\n"
            "0.9 (set|start)( me)?( a| an)? timer( for)? {subject}\n"
            "0.9 <light> on\n"
            "0.9 count ?down {subject}\n"
            "0.9 (open|launch)( {app})?\n"
            "0.9 a|b\n"
            "0.9 .*\\bbattery\\b.*\n"
            "0.9 call {number=\\+?[\\d(][\\d ()-]*\\d}\n"
        )
        self.assertEqual(
            [
                (("set", "start"), ("timer",)),
                (("torch", "flashlight"), ("on",)),
                (("count",), ("down",)),
                (("open", "launch"),),
                (),
                (("battery",),),
                (("call",),),
            ],
            [p.required for p in m.phrases["x"]],
        )

    def test_required_words_never_reject_a_match(self):  # L requiredWordsNeverRejectAMatch
        m = english(
            lists={
                "types": ["messages", "notes"],
                "flags": ["unread"],
                "scopes": ["contacts", "calendar"],
                "pages": ["battery", "wifi"],
            }
        )
        sentences = [
            "set a timer for 10 minutes", "10 minute timer", "countdown 5 minutes",
            "count down from 30 seconds", "wake me up at 7am", "set an alarm", "show my alarms",
            "what alarms do i have", "directions to the eiffel tower", "navigate",
            "find coffee near me", "how do i get to the station", "search the web for kotlin",
            "google cats", "play some jazz", "listen to rain", "open example.org", "example.org/path",
            "open a website", "take a photo", "record a video", "record a voice note",
            "start recording", "add dinner tomorrow at 8pm", "add an event", "call 555 0100", "call",
            "text 555 0100 running late", "send a text to 555 0100 hi", "turn on the flashlight",
            "torch off", "what's my battery", "battery", "how much battery is left", "open camera",
            "open", "open wifi settings", "settings", "what time is it", "what's the date today",
            "what day is it", "which android version is this", "search my notes for milk",
            "search for milk", "unread messages", "messages from sam", "what did sam say", "unread",
            "what's 18% of 240", "2+2", "5 miles in km", "how many days until christmas",
            "what date is 3 weeks from now", "when is halloween", "hii", "thanks", "what can you do",
            "what's my next meeting", "what's on my calendar tomorrow", "am i free on friday",
            "call sam lee", "text mom saying hi", "how many cups in a liter",
            "convert 212 f to celsius", "square root of 81", "search my phone for milk",
            "what's on my notes", "is my phone charged", "how full is my phone", "juice left on my phone",
            "how much power do i have left", "write me a poem about the sea", "tell me a joke",
            "make up a bedtime story about a dragon", "compose a haiku", "read me my unread messages",
            "look up dentist on my phone", "find sam in my contacts", "search spotify for jazz", "find milk",
            "search for battery", "find wifi settings", "search for milk for dinner", "search my phone",
            "search for", "find my notes", "find milk in my notes", "find battery level",
            "search google for kotlin", "search for kotlin on google", "find the dentist in my calendar",
            "summarize this", "summarize: the meeting moved. bring slides.",
            "tl;dr the meeting moved to friday", "give me the gist of this: we won",
            "summarize my unread messages", "summarize messages from sam", "summarize my unread",
            "summarize what sam said", "give me the gist of my notes", "give me the gist",
            "what's the short version", "email sam about the meeting tomorrow",
            "write an email to sam@example.com saying hi", "draft an email about the report to alex",
            "email to sam about lunch", "email about lunch to sam", "send an email about the report", "email",
            "draft a text to mom saying i'm late", "compose a message to sam", "write a text to 555 0100 saying hi",
            "reply to sam", "what should i reply to sam's last message", "suggest some replies for mom",
            "start the torch", "start camera", "start an email about lunch to sam", "email about lunch to say hi",
            "reply to sam saying ok", "answer sam", "answer sam saying ok", "answer whitney", "respond to sam",
            "email re lunch", "email re lunch to sam", "mail", "find milk in my apps", "find my phone",
            "where's my phone", "i lost my phone", "email 555 0100", "draft an email to 555 0100",
            "condense this article: we won", "summarize this article", "give me the gist of this report: we won",
            "record a voice memo", "what commands use", "what commands can i use", "call someone", "dial a number",
            "call anyone", "phone battery left", "phone info", "add an alarm for 7am", "add a timer for 5 minutes",
            "add a 10 minute timer", "schedule tomorrow", "schedule dinner tomorrow at 8pm",
            "what's new", "whats new", "anything new", "anything new from messages", "is there anything new from sam",
            "what's new in my shopping list app", "any updates from the notes app", "any news", "what did i miss",
            "what happened in messages", "who am i", "what's my name", "what's my number", "what is my phone number",
            "what's my email address", "who is my mom", "who's my brother", "tell me who my boss is",
            "remember that sam lee is my brother", "remember my office is 12 main st", "remember mom is jane doe",
            "my office is at 12 main st", "my name is alex", "call my mom", "directions to my office",
            "damn you are fast", "you process so fast", "good job veya", "that was quick", "you're useless",
            "that's not what i meant", "call me mary", "call me back later", "phone full", "phone charged enough",
            "show battery", "start battery", "show wifi",
        ]  # fmt: skip
        matched = 0
        for phrases in m.phrases.values():
            for phrase in phrases:
                for text in sentences:
                    if phrase.compiled.fullmatch(text):
                        matched += 1
                        self.assertTrue(phrase.may_match(text), f"{phrase.intent} {phrase.regex} rejected {text!r}")
        self.assertGreater(matched, len(sentences))

    def test_every_phrase_of_the_snapshot_compiles(self):
        lexicon = load(ROOT / "data/lexicon/en.lex")
        installed = {"capability.app": ["strava"], "capability.inventory.feature": ["history"]}
        installed |= {"shortcut.app": ["camera"], "shortcut.label": ["selfie"]}
        m = english(lists={"types": ["notes"], "flags": ["unread"], **installed})
        for intent in lexicon.intents:
            self.assertEqual(len(lexicon.phrases[intent]), len(m.compile(intent)), intent)


class NormalizeTest(unittest.TestCase):
    def setUp(self):
        self.normalize = english().normalize
        self.bare = matcher("[intent x]\n0.9 x").normalize

    def test_normalizes_case_fillers_and_punctuation(self):  # U normalizesCaseFillersAndPunctuation
        self.assertEqual("turn on the flashlight", self.normalize("Hey Veya, please turn on the FLASHLIGHT!"))

    def test_without_fillers_every_word_stays(self):  # U withoutFillersEveryWordStays
        self.assertEqual("please open maps", self.bare("Please open Maps"))

    def test_collapses_whitespace(self):  # U collapsesWhitespace
        self.assertEqual("open settings", self.bare("  open    settings  "))

    def test_keeps_inner_apostrophes(self):  # U keepsInnerApostrophes
        self.assertEqual("what's my battery", self.bare("What’s my battery?"))

    def test_wake_words_go_only_from_the_start(self):  # U wakeWordsGoOnlyFromTheStart
        self.assertEqual("call veya test", self.normalize("Hey Veya, call Veya Test"))
        self.assertEqual("what time is it", self.normalize("Veya what time is it"))


class ResolveTest(unittest.TestCase):
    ENGINE = (
        "[intent battery]\n0.95 (what's )?(my )?battery( level| percentage)?\n"
        "[intent torch.on]\n0.95 turn on (the )?(flashlight|torch)\n"
        "[intent open.app]\n0.8 (open|launch|start) {app=.+}\n"
    )

    def test_matches_the_best_handler(self):  # E matchesTheBestHandler
        self.assertEqual("battery", matcher(self.ENGINE).resolve("What's my battery percentage?").intent)

    def test_extracts_entities(self):  # E extractsEntities
        found = matcher(self.ENGINE, intents=["open.app"]).resolve("Open Camera").match
        self.assertEqual({"app": "camera"}, found.slots)
        self.assertEqual("camera", found.text[slice(*found.spans["app"])])

    def test_returns_no_match_for_open_questions(self):  # E returnsNoMatchForOpenQuestions
        m = matcher(self.ENGINE)
        self.assertEqual("none", m.resolve("why is the sky blue").kind)
        self.assertEqual("none", m.resolve("   ").kind)

    def test_ignores_matches_below_threshold(self):  # E ignoresMatchesBelowThreshold
        self.assertEqual("none", matcher("[intent weak]\n0.4 weather").resolve("weather").kind)

    def test_reports_ambiguity_between_close_matches(self):  # E reportsAmbiguityBetweenCloseMatches
        found = matcher("[intent settings.wifi]\n0.9 open wifi\n[intent open.app]\n0.85 open {app=.+}").resolve(
            "open wifi"
        )
        self.assertEqual("ambiguous", found.kind)
        self.assertEqual(["settings.wifi", "open.app"], [c.intent for c in found.candidates])

    def test_clear_winner_is_not_ambiguous(self):  # E clearWinnerIsNotAmbiguous
        m = matcher("[intent settings.wifi]\n0.95 open wifi( settings)?\n[intent open.app]\n0.7 open {app=.+}")
        self.assertEqual("settings.wifi", m.resolve("open wifi settings").intent)

    def test_margins_use_32_bit_floats(self):
        # 0.8f - 0.7f is just above 0.1f, so Veya is not ambiguous here; doubles would agree by luck.
        m = matcher("[intent a]\n0.8 go\n[intent b]\n0.7 go")
        self.assertEqual("a", m.resolve("go").intent)

    def test_equal_confidence_keeps_the_earlier_phrase(self):
        m = matcher("[intent x]\n0.9 open {app}\n0.9 open {thing}")
        self.assertEqual({"app": "maps"}, m.match("open maps", "x").slots)

    def test_a_higher_later_phrase_wins(self):
        m = matcher("[intent x]\n0.8 open {app}\n0.9 open {thing}")
        self.assertEqual({"thing": "maps"}, m.match("open maps", "x").slots)

    def test_slot_values_are_trimmed_and_empty_ones_dropped(self):
        found = matcher("[intent x]\n0.9 say{a=\\s*}{b=.+}").match("say  hi ", "x")
        self.assertEqual({"b": "hi"}, found.slots)

    def test_veto_emulates_unmirrored_handler_checks(self):
        m = matcher("[intent a]\n0.9 go\n[intent b]\n0.85 go")
        self.assertEqual("ambiguous", m.resolve("go").kind)
        self.assertEqual("a", m.resolve("go", veto={"b"}).intent)


if __name__ == "__main__":
    unittest.main()
