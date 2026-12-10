# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Sentences Veya's own tests route, with the intent (and slots, where a test shows them) they expect.

Each row names its source test in Veya (at the commit in veya.toml):
  D = platform/android/src/test/kotlin/org/prauga/assistant/platform/android/DeviceHandlersTest.kt
  C = capabilities/src/test/kotlin/org/prauga/assistant/capabilities/commands/CapabilityCommandsTest.kt
  X = platform/binder/src/test/kotlin/org/prauga/assistant/platform/binder/ContextHandlersTest.kt
  S = capabilities/src/test/kotlin/org/prauga/assistant/capabilities/search/PhoneSearchTest.kt
  M = platform/binder/src/test/kotlin/org/prauga/assistant/platform/binder/SummaryHandlersTest.kt
  Q = platform/binder/src/test/kotlin/org/prauga/assistant/platform/binder/QuickReplyHandlerTest.kt
Each file builds its engine from a different set of handlers; the matcher uses the same set.

`veto` names intents that a handler check this matcher does not mirror (docs/matcher.md) rejects in
Veya for that sentence; the row says which check. Slots are compared only where the test shows them. `model` is
the card the model should give where the rules find nothing and Veya consults it.
"""

import unittest
from dataclasses import dataclass, field

from veya_model.matcher import (
    CAPABILITY_INTENTS,
    CONTEXT_INTENTS,
    DEVICE_INTENTS,
    HANDLER_CHECKS,
    REPLY_INTENTS,
    SEARCH_INTENTS,
    english,
)

DEVICE = dict(intents=DEVICE_INTENTS)
DEVICE_COMMANDS = dict(intents=DEVICE_INTENTS + CAPABILITY_INTENTS)
CONTEXT = dict(
    intents=CONTEXT_INTENTS,
    fillers=False,  # ContextHandlersTest builds its IntentEngine without fillers
    lists={
        "types": ["messages", "texts", "message", "chats", "conversations", "notes", "memos"],
        "flags": ["unread", "new"],
    },
)
# PhoneSearchTest adds a stand-in vocabulary handler (a plain PatternMatcher over context.vocabulary's
# phrases) that knows "memos" and "unread"; the rows below resolve the same with VocabularyPhrases' rules.
SEARCH = dict(
    intents=DEVICE_INTENTS + CAPABILITY_INTENTS + SEARCH_INTENTS + ("context.vocabulary",),
    lists={"types": ["memos"], "flags": ["unread"]},
)
# SummaryHandlersTest builds ContextHandlers with fillers; until a messages app is connected nothing is
# declared, so the vocabulary and app-data summary handlers have no phrases.
SUMMARIES = dict(intents=CONTEXT_INTENTS)
SUMMARIES_CONNECTED = dict(
    intents=CONTEXT_INTENTS,
    lists={"types": ["messages", "texts", "message"], "flags": ["unread", "new"]},
)
REPLIES = dict(intents=REPLY_INTENTS)
ARTICLE = (  # SummaryHandlersTest.article, shortened: only its first words decide the route
    "The city council approved the new park budget on Monday. It rained all afternoon."
)
CALC = "math.calculate"  # Arithmetic.evaluate fails or the bare value is not asked for


@dataclass(frozen=True)
class Row:
    text: str
    intent: str | None  # None: Veya resolves nothing
    source: str
    slots: dict = field(default_factory=dict)
    veto: tuple = ()
    model: str | None = None  # where Veya's rules answer nothing and consult the model: the card it should give


ROWS = {
    "D": (
        DEVICE,
        [
            Row("What's my battery percentage?", "device.battery", "D routesCommonCommands"),
            Row("how much battery is left", "device.battery", "D routesCommonCommands"),
            Row("Turn on the flashlight", "device.torch.on", "D routesCommonCommands"),
            Row("torch off", "device.torch.off", "D routesCommonCommands"),
            Row("Open Settings", "settings.open", "D routesCommonCommands"),
            Row("open wifi settings", "settings.open", "D routesCommonCommands"),
            Row("open battery saver settings", "settings.open", "D routesCommonCommands"),
            Row("open camera", "app.open", "D routesCommonCommands"),
            Row("What time is it?", "time.now", "D routesCommonCommands"),
            Row("what's the date today", "date.today", "D routesCommonCommands"),
            Row("which android version is this", "device.info", "D routesCommonCommands"),
            *(
                Row(text, "device.battery", "D routesCommonCommands")
                for text in ("is my phone charged", "how full is my phone", "juice left on my phone", "power left")
            ),
            Row("tell me a joke", "writer.answer", "D routesCommonCommands"),
            Row("Write me a poem about the sea", "writer.answer", "D routesCommonCommands"),
            Row(
                "why do batteries wear out over the years and what can I do",
                None,
                "D leavesOpenQuestionsUnmatched",
                veto=(CALC,),  # "over" is an operator word, but the text does not evaluate
            ),
            Row("what is the meaning of life", None, "D leavesOpenQuestionsUnmatched"),
            Row("open", "app.open", "D openWithoutAnAppAsksForIt"),
            Row("device info", "device.info", "D answersDeviceInfoAndTime"),
            Row("what time is it", "time.now", "D answersDeviceInfoAndTime"),
            Row("What's 18% of 240?", CALC, "D answersArithmeticExactly"),
            Row("(2 + 3) × 4", CALC, "D answersArithmeticExactly"),
            Row("0.1 + 0.2", CALC, "D answersArithmeticExactly"),
            Row("what is the square root of 81", CALC, "D answersArithmeticExactly"),
            Row("1000 * 1000", CALC, "D answersArithmeticExactly"),
            Row("42", None, "D aPlainNumberOrOtherCommandIsNotArithmetic", veto=(CALC,)),
            Row("battery 50%", "device.battery", "D aPlainNumberOrOtherCommandIsNotArithmetic", veto=(CALC,)),
            Row("5 miles in km", "math.convert", "D convertsUnits"),
            Row("Convert 212 F to Celsius", "math.convert", "D convertsUnits"),
            Row("how many cups in a liter?", "math.convert", "D convertsUnits"),
            Row("what's 100 km/h in mph", "math.convert", "D convertsUnits", veto=(CALC,)),
            Row("open maps in organic maps", "app.open", "D convertsUnits"),
            Row("how many days until christmas", "date.until", "D routesDateQuestions"),
            Row("How long until the 25th of December?", "date.until", "D routesDateQuestions"),
            Row("what date is 3 weeks from now", "date.which", "D routesDateQuestions"),
            Row("when is halloween", "date.which", "D routesDateQuestions"),
            Row("what day is it", "date.today", "D routesDateQuestions", veto=("date.which",)),  # "it"
            Row(
                "when is my dentist appointment",
                None,
                "D routesDateQuestions",
                veto=("date.which",),  # not a date
            ),
            Row("what's my next meeting", "calendar.next", "D readsTheCalendar"),
            Row("what's on my calendar today", "calendar.day", "D readsTheCalendar"),
            Row("what do i have tomorrow", "calendar.day", "D readsTheCalendar"),
            Row("am i free on friday", "calendar.day", "D readsTheCalendar"),
            Row("what do i have for dinner", None, "D readsTheCalendar", veto=("calendar.day",)),
            Row("Hii", "talk.greeting", "D answersSmallTalk"),
            Row("heyyy veya", "talk.greeting", "D answersSmallTalk"),
            Row("good morning", "talk.greeting", "D answersSmallTalk"),
            Row("thanks!", "talk.thanks", "D answersSmallTalk"),
            Row("who are you?", "talk.identity", "D answersSmallTalk"),
            Row("what can you do", "talk.help", "D answersSmallTalk"),
            Row("how are you", "talk.wellbeing", "D answersSmallTalk"),
            Row("bye", "talk.goodbye", "D answersSmallTalk"),
            # the rules leave it to the model, which hands it to the writer (WriterAnswerHandler, since 33275a5)
            Row("hi can you tell me a joke about cats", None, "D answersSmallTalk", model="writer.answer"),
            Row("hello", "talk.greeting", "D answersSmallTalk"),
            Row("what commands can you use", "talk.help", "D routesCommonCommands"),
            Row("which things can I say", "talk.help", "D routesCommonCommands"),
            *(
                Row(text, "device.find", "D findMyPhoneOpensAFinderAppOrSaysThereIsNone")
                for text in ("find my phone", "where's my phone", "i lost my phone", "locate my device")
            ),
            *(
                Row(text, "talk.compliment", "D takesComplimentsAndComplaints")
                for text in (
                    "damn you are fast", "you process so fast", "you're so smart", "wow that was quick",
                    "good job veya", "well done", "i love you", "you rock",
                )
            ),
            *(
                Row(text, "talk.complaint", "D takesComplimentsAndComplaints")
                for text in ("you're useless", "that's wrong", "that's not what i meant", "you don't understand me")
            ),
            Row("that's a fast car", None, "D takesComplimentsAndComplaints"),
            Row("you are a teacher at my school", None, "D takesComplimentsAndComplaints"),
        ],
    ),
    "C": (
        DEVICE_COMMANDS,
        [
            *(
                Row(text, intent, "C understandsQuestionsAboutTheUserAndWhatTheySaved")
                for text, intent in (
                    ("who am i", "me.name"), ("what's my name", "me.name"), ("what's my number", "me.number"),
                    ("what is my phone number", "me.number"), ("what's my email address", "me.email"),
                    ("who is my mom", "me.relation"), ("remember that Sam Lee is my brother", "me.relation.save"),
                    ("remember my office is 12 Main St", "me.relation.save"),
                    ("remember mom is Jane Doe", "me.relation.save"), ("my office is at 12 Main St", "me.relation.save"),
                    ("my name is Alex", "me.relation.save"), ("call my mom", "command.call.contact"),
                    ("directions to my office", "command.map"), ("what's my battery", "device.battery"),
                    ("my battery is low", "device.battery"), ("call me Mary", "me.relation.save"),
                    ("is my phone charged", "device.battery"), ("phone full", "device.battery"),
                    ("phone charged enough", "device.battery"), ("show battery", "device.battery"),
                    ("start battery", "device.battery"), ("show wifi", "settings.open"), ("call me back later", None),
                )
            ),
            # Veya keeps the capitals the user typed ("Al"); the matcher's slots are normalised
            Row("call me Al", "me.relation.save", "C savesWhatTheUserSaysAndAnswersFromIt", slots={"value": "al"}),
            Row("set a timer for 10 minutes", "command.timer", "C understandsEachCommand"),
            Row("10 minute timer", "command.timer", "C understandsEachCommand"),
            Row("set an alarm for 7am", "command.alarm", "C understandsEachCommand"),
            Row("wake me up at 6:30", "command.alarm", "C understandsEachCommand"),
            Row("show my alarms", "command.alarms", "C understandsEachCommand"),
            Row("directions to the eiffel tower", "command.map", "C understandsEachCommand"),
            Row("find coffee near me", "command.map", "C understandsEachCommand"),
            Row("search the web for kotlin flows", "command.web", "C understandsEachCommand"),
            Row("play lo-fi beats", "command.play", "C understandsEachCommand"),
            Row("open example.org", "command.link", "C understandsEachCommand"),
            Row("take a photo", "command.photo", "C understandsEachCommand"),
            Row("record a video", "command.video", "C understandsEachCommand"),
            Row("start recording", "command.audio", "C understandsEachCommand"),
            Row("add dinner with sam tomorrow at 8", "command.event", "C understandsEachCommand"),
            Row("call +1 555 123 4567", "command.call", "C understandsEachCommand"),
            Row("text 5551234 running late", "command.text", "C understandsEachCommand"),
            Row("what's my battery", "device.battery", "C everyDocumentedExampleIsUnderstood"),
            Row("turn on the flashlight", "device.torch.on", "C everyDocumentedExampleIsUnderstood"),
            Row("turn off the flashlight", "device.torch.off", "C everyDocumentedExampleIsUnderstood"),
            Row("what time is it", "time.now", "C everyDocumentedExampleIsUnderstood"),
            Row("open wifi settings", "settings.open", "C everyDocumentedExampleIsUnderstood"),
            Row("open camera", "app.open", "C everyDocumentedExampleIsUnderstood"),
            Row("set a timer for 5 minutes", "command.timer", "C everyDocumentedExampleIsUnderstood"),
            Row("wake me up at 7", "command.alarm", "C everyDocumentedExampleIsUnderstood"),
            Row("show my alarms", "command.alarms", "C everyDocumentedExampleIsUnderstood"),
            Row("navigate to the station", "command.map", "C everyDocumentedExampleIsUnderstood"),
            Row("search the web for pasta recipes", "command.web", "C everyDocumentedExampleIsUnderstood"),
            Row("open example.org", "command.link", "C everyDocumentedExampleIsUnderstood"),
            Row("play some jazz", "command.play", "C everyDocumentedExampleIsUnderstood"),
            Row("take a photo", "command.photo", "C everyDocumentedExampleIsUnderstood"),
            Row("record a voice note", "command.audio", "C everyDocumentedExampleIsUnderstood"),
            Row("add lunch with Alex tomorrow at 1pm", "command.event", "C everyDocumentedExampleIsUnderstood"),
            Row("what's my next meeting", "calendar.next", "C everyDocumentedExampleIsUnderstood"),
            Row("am I free on friday", "calendar.day", "C everyDocumentedExampleIsUnderstood"),
            Row("call Sam Lee", "command.call.contact", "C everyDocumentedExampleIsUnderstood"),
            Row("text mom saying hi", "command.text.contact", "C everyDocumentedExampleIsUnderstood"),
            Row("call 555 0100", "command.call", "C everyDocumentedExampleIsUnderstood"),
            Row("what's 18% of 240", CALC, "C everyDocumentedExampleIsUnderstood"),
            Row("seven times six", CALC, "C everyDocumentedExampleIsUnderstood"),
            Row("square root of 81", CALC, "C everyDocumentedExampleIsUnderstood"),
            Row("5 miles in km", "math.convert", "C everyDocumentedExampleIsUnderstood"),
            Row("convert 212 f to celsius", "math.convert", "C everyDocumentedExampleIsUnderstood"),
            Row("how many cups in a liter", "math.convert", "C everyDocumentedExampleIsUnderstood"),
            Row("how many days until christmas", "date.until", "C everyDocumentedExampleIsUnderstood"),
            Row("what date is 3 weeks from now", "date.which", "C everyDocumentedExampleIsUnderstood"),
            Row("when is halloween", "date.which", "C everyDocumentedExampleIsUnderstood"),
            Row("start maps", "app.open", "C leavesOtherRequestsToTheirHandlers"),
            Row("add a contact", None, "C leavesOtherRequestsToTheirHandlers", veto=("command.event",)),
            Row("call mom", "command.call.contact", "C leavesOtherRequestsToTheirHandlers"),
            Row("set a timer for an hour and a half", "command.timer", "C startsATimerWithoutShowingTheClock"),
            Row("wake me up at 6:30 am", "command.alarm", "C setsAlarmsOnlyWithinADay"),
            Row(
                "Directions to the Eiffel Tower in Organic Maps",
                "command.map",
                "C aNamedAppGetsTheWorkAndKeepsTheUsersCapitals",
            ),
            Row("add Dinner with Sam tomorrow at 8pm", "command.event", "C wordsThatAreNotAnAppStayInTheSubject"),
            Row(
                "search the web for kotlin flows",
                "command.web",
                "C webSearchSaysItGoesOnline",
                slots={"subject": "kotlin flows"},
            ),
            Row("open Example.org/Docs/Intro", "command.link", "C linksKeepTheirCase"),
            Row("call +1 (555) 123-4567", "command.call", "C numbersAreDialledAndTextedButNeverSent"),
            Row(
                "text 555 1234 running late",
                "command.text",
                "C numbersAreDialledAndTextedButNeverSent",
                slots={"subject": "running late"},
            ),
            Row("take a photo of the sunset", "command.photo", "C capturesOpenTheCameraApp"),
            Row("set a timer", "command.timer", "C aMissingDetailIsAskedFor"),
            Row("set an alarm", "command.alarm", "C aMissingDetailIsAskedFor"),
            Row("call", "command.call", "C aMissingDetailIsAskedFor"),
            Row("navigate", "command.map", "C aMissingDetailIsAskedFor"),
            Row("search the web", "command.web", "C aMissingDetailIsAskedFor"),
            Row("play", "command.play", "C aMissingDetailIsAskedFor"),
            Row("open a website", "command.link", "C aMissingDetailIsAskedFor"),
            Row("add an event", "command.event", "C aMissingDetailIsAskedFor"),
            Row("text mom saying running late", "command.text.contact", "C callsAndTextsPeopleByName"),
            Row("message Sam Lee I'm outside", "command.text.contact", "C callsAndTextsPeopleByName"),
            Row("call alex", "command.call.contact", "C saysWhenANameIsMissingOrUnclear"),
            Row("call bob", "command.call.contact", "C saysWhenANameIsMissingOrUnclear"),
            Row("directions to the station", "command.map", "C thePreferredAppWinsOverTheDefaultButNotOverANamedOne"),
            Row("email", "compose.email", "C aMissingDetailIsAskedFor"),
            Row("write an email", "compose.email", "C aMissingDetailIsAskedFor"),
            Row("draft a text", "compose.message", "C aMissingDetailIsAskedFor"),
            Row("compose a message to sam lee", "compose.message", "C aMissingDetailIsAskedFor"),
            Row("email Sam Lee", "compose.email", "C contactsNeedPermissionFirst"),
            Row("email sam@example.com", "compose.email.address", "C contactsNeedPermissionFirst"),
            Row("email sam about the meeting tomorrow", "compose.email", "C emailsAContactWithTheSubjectAndTextReady"),
            Row("draft an email to Alex Roy about the report", "compose.email", "C emailsAContactWithTheSubjectAndTextReady"),
            Row(
                "write an email to sam@example.com saying hi",
                "compose.email.address",
                "C emailsAContactWithTheSubjectAndTextReady",
                slots={"to": "sam@example.com", "body": "hi"},
            ),
            Row("send an email about lunch to sam", "compose.email", "C emailsAContactWithTheSubjectAndTextReady"),
            Row(
                "email to Sam Lee about lunch",
                "compose.email",
                "C understandsEmailingToSomeoneAndAboutSomething",
                slots={"to": "sam lee", "about": "lunch"},
            ),
            Row(
                "email about lunch to sam",
                "compose.email",
                "C understandsEmailingToSomeoneAndAboutSomething",
                slots={"to": "sam", "about": "lunch"},
            ),
            Row(
                "send an email about the report",
                "compose.email",
                "C understandsEmailingToSomeoneAndAboutSomething",
                slots={"to": None, "about": "the report"},
            ),
            Row("email from sam", None, "C understandsEmailingToSomeoneAndAboutSomething"),
            Row("Email Sam, about lunch", "compose.email", "C aCommaAfterTheNameOrAddressIsNotPartOfIt", slots={"to": "sam"}),
            Row(
                "Email pat@example.org, saying hi",
                "compose.email.address",
                "C aCommaAfterTheNameOrAddressIsNotPartOfIt",
                slots={"to": "pat@example.org"},
            ),
            Row("Draft a text to Mom, saying hi", "compose.message", "C aCommaAfterTheNameOrAddressIsNotPartOfIt", slots={"to": "mom"}),
            Row(
                "Write an email to Pat@Example.org saying I'll be late tonight",
                "compose.email.address",
                "C aTypedAddressIsUsedAsItIs",
            ),
            Row("email Mom", "compose.email", "C saysWhenNoEmailAddressIsKnown"),
            Row("email alex about dinner", "compose.email", "C saysWhenNoEmailAddressIsKnown"),
            Row("email sam@example.com about lunch", "compose.email.address", "C anEmailWithNoMailAppSaysSo"),
            Row(
                "draft a text to mom saying I'm late",
                "compose.message",
                "C draftsATextAndAsksForTheWordsWhenMissing",
                slots={"to": "mom", "body": "i'm late"},
            ),
            Row(
                "write a text to 555 0100 saying hi",
                "command.text",
                "C draftsATextAndAsksForTheWordsWhenMissing",
                slots={"number": "555 0100", "subject": "hi"},
            ),
            Row(
                "Draft a text to Mom saying: Could you call me back?!",
                "compose.message",
                "C aMessageKeepsTheWordsAndPunctuationTheUserTyped",
            ),
            Row(
                "Email sam@example.com saying Would you like to come on Friday?",
                "compose.email.address",
                "C aMessageKeepsTheWordsAndPunctuationTheUserTyped",
            ),
            Row("emal sam lee", None, "C aNearMissSuggestsWritingAnEmailOrDraftingAText"),
            Row("start an email about lunch to sam", "compose.email", "C startingSomethingThatIsACommandIsNotOpeningAnApp"),
            Row("start the torch", "device.torch.on", "C startingSomethingThatIsACommandIsNotOpeningAnApp"),
            Row("start camera", "app.open", "C startingSomethingThatIsACommandIsNotOpeningAnApp"),
            Row(
                "email about lunch to say hi",
                "compose.email",
                "C toSayAfterTheTopicIsTheTextNotTheRecipient",
                slots={"about": "lunch", "body": "hi", "to": None},
            ),
            Row(
                "write an email about lunch to say hi",
                "compose.email",
                "C toSayAfterTheTopicIsTheTextNotTheRecipient",
                slots={"about": "lunch", "body": "hi", "to": None},
            ),
            Row("email about lunch to sam", "compose.email", "C toSayAfterTheTopicIsTheTextNotTheRecipient", slots={"to": "sam"}),
            Row("email re lunch", "compose.email", "C reStartsTheTopicAndMailAloneAsksWhoToEmail", slots={"about": "lunch", "to": None}),
            Row(
                "email re lunch to sam",
                "compose.email",
                "C reStartsTheTopicAndMailAloneAsksWhoToEmail",
                slots={"about": "lunch", "to": "sam"},
            ),
            Row("mail", "compose.email", "C reStartsTheTopicAndMailAloneAsksWhoToEmail", slots={"to": None}),
            *(
                Row(text, "compose.email.address", "C emailingANumberSaysHowToTextItInstead")
                for text in ("email 555 0100", "draft an email to 555 0100", "email +1 555 0100 about lunch")
            ),
            *(
                Row(text, "command.audio", "C aVoiceMemoIsOneThingToRecord", slots={"subject": None})
                for text in ("record a voice memo", "record a voice note", "record a voice recording")
            ),
            *(
                Row(text, "command.call", "C callingSomeoneAsksWhoAndPhoneQuestionsAreNotCalls", slots={"subject": None})
                for text in ("call someone", "dial a number", "call anyone", "dial anybody")
            ),
            Row("phone battery left", "device.battery", "C callingSomeoneAsksWhoAndPhoneQuestionsAreNotCalls"),
            Row("phone info", "device.info", "C callingSomeoneAsksWhoAndPhoneQuestionsAreNotCalls"),
            Row("call sam", "command.call.contact", "C callingSomeoneAsksWhoAndPhoneQuestionsAreNotCalls"),
            Row("phone mom", "command.call.contact", "C callingSomeoneAsksWhoAndPhoneQuestionsAreNotCalls"),
            Row("add an alarm for 7am", "command.alarm", "C addingAnAlarmIsAnAlarmAndScheduleTomorrowShowsTheDay"),
            Row("add alarm at 6:30", "command.alarm", "C addingAnAlarmIsAnAlarmAndScheduleTomorrowShowsTheDay"),
            Row("add an alarm", "command.alarm", "C addingAnAlarmIsAnAlarmAndScheduleTomorrowShowsTheDay"),
            Row(
                "schedule tomorrow",
                "calendar.day",
                "C addingAnAlarmIsAnAlarmAndScheduleTomorrowShowsTheDay",
                veto=("command.event",),  # no time to split off the title
            ),
            Row(
                "schedule dinner tomorrow at 8pm",
                "command.event",
                "C addingAnAlarmIsAnAlarmAndScheduleTomorrowShowsTheDay",
                veto=("calendar.day",),  # "dinner tomorrow at 8pm" is not a day
            ),
            Row("add a timer for 5 minutes", "command.timer", "C addingATimerSetsATimer", slots={"subject": "5 minutes"}),
            Row(
                "add a 10 minute timer",
                "command.timer",
                "C addingATimerSetsATimer",
                veto=("command.event",),  # "a 10 minute timer" has no time to split off
            ),
            Row("add a timer", "command.timer", "C addingATimerSetsATimer", slots={"subject": None}),
        ],
    ),
    "X": (
        CONTEXT,
        [
            Row("any unread texts", "context.vocabulary", "X understandsWordsTheAppsDeclared"),
            Row("show me my new texts", "context.vocabulary", "X understandsWordsTheAppsDeclared"),
            Row(
                "notes about groceries",
                "context.vocabulary",
                "X understandsWordsTheAppsDeclared",
                slots={"subject": "groceries"},
            ),
            Row("my memos", "context.vocabulary", "X understandsWordsTheAppsDeclared"),
            Row("texts from Sam", "context.vocabulary", "X understandsPeopleAndApps", slots={"subject": "sam"}),
            # VocabularyHandler reports its messages phrases as context.vocabulary; the label is the phrase's.
            Row("what did Sam say", "context.vocabulary.messages", "X understandsPeopleAndApps", slots={"subject": "sam"}),
            Row("unread texts in Notes", "context.vocabulary", "X understandsPeopleAndApps"),
            Row("search texts for dinner", "context.vocabulary", "X aDeclaredTypeIsUnderstood"),
            Row("what's on my texts", "context.vocabulary", "X aDeclaredTypeIsUnderstood"),
            Row("read me my texts", "context.vocabulary", "X aDeclaredTypeIsUnderstood"),
            Row("search for dinner", None, "X aDeclaredTypeIsUnderstood"),
            Row("what's on tv", None, "X aDeclaredTypeIsUnderstood"),  # search.phone isn't in this engine
            Row("why do messages fail to send", None, "X leavesOpenQuestionsAlone"),
            Row("show my recipes", None, "X leavesOpenQuestionsAlone"),
            Row("any new texts", "context.vocabulary", "X understandsAnAppsWordsWhileItIsDisconnected"),
        ],
    ),
    "S": (
        SEARCH,
        [
            *(
                Row(text, "search.phone", "S everySearchPhraseMeansOneIntent")
                for text in (
                    "search for milk", "find milk", "look up milk", "search my phone for milk",
                    "search the phone for milk", "look up milk on my phone", "search for milk on my phone",
                    "find sam in my contacts", "search my contacts for sam", "search spotify for jazz",
                )
            ),
            *(
                Row(text, "search.phone", "S looksForWhatFollowsMyOrThe", slots={"query": query})
                for text, query in (
                    ("find my notes", "notes"), ("look up the weather", "weather"),
                    ("find a restaurant", "restaurant"), ("find the dentist in my calendar", "dentist"),
                    ("look up my mom on my phone", "mom"), ("find my", "my"),
                )
            ),
            *(
                Row(text, "search.phone", "S aSearchWithNothingToLookForAsksWhatToFind", slots={"query": None})
                for text in ("search", "find", "look up", "search for", "search my phone", "search my phone for")
            ),
            Row("serch for milk", None, "S aMisspelledSearchIsSuggested"),
            Row("search the web for kotlin", "command.web", "S webAndAppWordsKeepTheirOwnIntents"),
            Row("search for kotlin online", "command.web", "S webAndAppWordsKeepTheirOwnIntents", slots={"subject": "kotlin"}),
            Row("search google for kotlin", "command.web", "S webAndAppWordsKeepTheirOwnIntents"),
            Row("search for kotlin on google", "command.web", "S webAndAppWordsKeepTheirOwnIntents", slots={"subject": "kotlin"}),
            Row("search my memos for milk", "context.vocabulary", "S webAndAppWordsKeepTheirOwnIntents"),
            Row("find coffee near me", "command.map", "S webAndAppWordsKeepTheirOwnIntents"),
            Row("search for battery", "search.phone", "S aSettingsWordIsASearchNotABatteryQuestion"),
            Row("find battery settings", "search.phone", "S aSettingsWordIsASearchNotABatteryQuestion"),
            Row("battery level", "device.battery", "S aSettingsWordIsASearchNotABatteryQuestion"),
            Row("find battery level", "device.battery", "S aSettingsWordIsASearchNotABatteryQuestion"),
            Row("search for my battery percentage", "device.battery", "S aSettingsWordIsASearchNotABatteryQuestion"),
            Row(
                "search for milk for dinner",
                "search.phone",
                "S forInTheQueryIsNotAnAppName",
                slots={"query": "milk for dinner", "app": None},
            ),
            Row(
                "search spotify for milk",
                "search.phone",
                "S saysHonestlyWhenNothingMatches",
                slots={"query": "milk", "app": "spotify"},
            ),
            Row(
                "search my contacts for milk",
                "search.phone",
                "S namingAPlaceSearchesOnlyThere",
                slots={"query": "milk", "app": "contacts"},
            ),
            Row("search notes for eggs", "search.phone", "S namingAPlaceSearchesOnlyThere", slots={"query": "eggs", "app": "notes"}),
            Row("find milk in my notes", "search.phone", "S findsInAConnectedAppNamedAtTheEnd", slots={"query": "milk", "app": "notes"}),
            Row(
                "look for jazz in the spotify app",
                "search.phone",
                "S findsInAConnectedAppNamedAtTheEnd",
                slots={"query": "jazz", "app": "spotify"},
            ),
            Row(
                "search for milk in my apps",
                "search.phone",
                "S myAppsIncludesWhatConnectedAppsShare",
                slots={"query": "milk", "app": "apps"},
            ),
            Row("find milk in my apps", "search.phone", "S inMyAppsNamesTheAppsPlace", slots={"query": "milk", "app": "apps"}),
        ],
    ),
    "M": (
        SUMMARIES,
        [
            Row(f"Summarize: {ARTICLE}", "summary.text", "M summarizesPastedTextAsTyped"),
            Row(f"tl;dr {ARTICLE}", "summary.text", "M understandsOtherWaysToAsk"),
            Row(f"Give me the gist of this: {ARTICLE}", "summary.text", "M understandsOtherWaysToAsk"),
            Row(f"hey veya, sum up {ARTICLE}", "summary.text", "M understandsOtherWaysToAsk"),
            Row(
                "please summarize this:\nPlease Call Sam.\nCan you?",
                "summary.text",
                "M keepsTheTextsOwnWordsAndLines",
                slots={"text": "call sam"},  # Veya restores the typed text from the raw request
            ),
            Row(
                "summarize this\nThis year we grew. That helped.",
                "summary.text",
                "M keepsTheTextsOwnWordsAndLines",
                slots={"text": "this year we grew. that helped"},
            ),
            Row("sum up for me the following: A. B. C.", "summary.text", "M keepsTheTextsOwnWordsAndLines", slots={"text": "a. b. c"}),
            *(
                Row(text, "summary.text", "M asksForTheTextWhenNoneFollows", slots={"text": None})
                for text in ("summarize this", "give me the gist", "what's the short version", "tl;dr")
            ),
            Row("sumarize", None, "M suggestsSummarizingWhenTheVerbIsMisspelled"),
            Row("what is the capital of france", None, "M suggestsSummarizingWhenTheVerbIsMisspelled"),
            Row("summarize the meeting moved to friday", "summary.text", "M saysWhenThereIsNothingToCut"),
            Row("summarize my unread messages", "summary.text", "M respectsGrantsAndSensitivity"),  # app turned off
            *(
                Row(text, "summary.text", "M whatThePastedTextIsIsNotPartOfIt", slots={"text": pasted})
                for text, pasted in (
                    ("condense this article: A. B. C.", "a. b. c"),
                    ("Summarize the email: Lunch moved.", "lunch moved"),
                    ("give me the gist of this report: We won.", "we won"),
                    ("summarize: Article one was passed.", "article one was passed"),
                )
            ),
            Row("summarize this article", "summary.text", "M whatThePastedTextIsIsNotPartOfIt", slots={"text": None}),
        ],
    ),
    "M connected": (
        SUMMARIES_CONNECTED,
        [
            Row(
                "summarize my unread messages",
                "summary.context",
                "M summarizesWhatAConnectedAppShares",
                slots={"flag": "unread", "type": "messages"},
            ),
            Row("summarize messages from sam", "summary.context", "M summarizesWhatSomeoneSaid", slots={"subject": "sam"}),
            # SummarizeContextHandler answers its messages phrases as summary.context; the label is the phrase's.
            Row("summarize what sam said", "summary.context.messages", "M summarizesWhatSomeoneSaid", slots={"subject": "sam"}),
            Row("tl;dr my unread", "summary.context.messages", "M summarizesWhatSomeoneSaid"),
            Row(f"summarize the text of this letter: {ARTICLE}", "summary.text", "M summarizesWhatSomeoneSaid"),
            Row("sumarize my unred mesages", None, "M suggestsSummarizingAppDataWhenWordsAreMisspelled"),
            Row("summarize my messages", "summary.context", "M keepsShortListsWhole"),
        ],
    ),
    "Q": (
        REPLIES,
        [
            Row("reply to Sam", "compose.reply", "Q understandsWaysToAskForAReply", slots={"to": "sam"}),
            Row(
                "what should I reply to sam's last message",
                "compose.reply",
                "Q understandsWaysToAskForAReply",
                slots={"to": "sam"},
            ),
            Row("how do i respond to Sam Lee", "compose.reply", "Q understandsWaysToAskForAReply", slots={"to": "sam lee"}),
            Row("suggest some replies for mom", "compose.reply", "Q understandsWaysToAskForAReply", slots={"to": "mom"}),
            Row("reply", "compose.reply", "Q understandsWaysToAskForAReply", slots={"to": None}),
            Row("reply to sam", "compose.reply", "Q offersRepliesToTheLatestMessageFromThatPerson"),
            Row("replly to sam", None, "Q aNearMissSuggestsReplying"),
            Row("reply to Bob", "compose.reply", "Q saysWhenThereIsNoMessage"),
            Row(
                "Reply to Sam saying OK, see you!",
                "compose.reply",
                "Q aReplyTheUserWordedIsTheOneOffered",
                slots={"to": "sam", "body": "ok, see you"},
            ),
            Row(
                "reply to sam that sounds good",
                "compose.reply",
                "Q aReplyTheUserWordedIsTheOneOffered",
                slots={"to": "sam", "body": "sounds good"},
            ),
            Row("reply to Bob saying hi", "compose.reply", "Q aReplyTheUserWordedIsTheOneOffered", slots={"to": "bob", "body": "hi"}),
            *(
                Row(text, "compose.reply", "Q answeringSomeoneWithoutToIsAReplyButAnsweringACallIsNot", slots={"to": to})
                for text, to in (("answer Sam", "sam"), ("respond to sam", "sam"), ("reply Sam Lee", "sam lee"))
            ),
            Row(
                "answer mom saying on my way",
                "compose.reply",
                "Q answeringSomeoneWithoutToIsAReplyButAnsweringACallIsNot",
                slots={"to": "mom", "body": "on my way"},
            ),
            *(
                Row(text, None, "Q answeringSomeoneWithoutToIsAReplyButAnsweringACallIsNot")
                for text in (
                    "answer the call",
                    "reply all",
                    "answer my messages",
                    "answer 42",
                    "answer what is 2 plus 2",
                    "answer who called",
                )
            ),
            Row("reply to sam lee", "compose.reply", "Q theNewestMessageWinsAcrossAppsOverAnOlderWordierOne"),
        ],
    ),
}  # fmt: skip


class RoutingTest(unittest.TestCase):
    def test_routes_every_sentence_like_veya(self):
        for name, (options, rows) in ROWS.items():
            m = english(**options)
            for row in rows:
                with self.subTest(row.text, source=row.source):
                    found = m.resolve(row.text, veto=row.veto)
                    detail = [(c.intent, c.confidence, dict(c.slots)) for c in found.candidates]
                    self.assertEqual(row.intent, found.intent, f"{found.kind} {detail}")
                    if row.slots:
                        self.assertEqual(row.slots, {k: found.match.slots.get(k) for k in row.slots})

    def test_vetoes_only_name_intents_with_unmirrored_checks(self):
        partial = {c.intent for c in HANDLER_CHECKS if c.mirrored != "yes"}
        for _, rows in ROWS.values():
            for row in rows:
                self.assertLessEqual(set(row.veto), partial, row.text)

    def test_without_a_message_type_the_messages_phrases_stay_out(self):
        m = english(**{**CONTEXT, "lists": {"types": ["notes", "memos"], "flags": []}})
        self.assertIn("context.vocabulary.messages", m.skipped)
        self.assertEqual("none", m.resolve("what did sam say").kind)
        self.assertEqual("context.vocabulary", m.resolve("my memos").intent)

    def test_emails_go_to_names_or_typed_addresses(self):  # EmailCommand.match, Addresses.starts
        m = english(**DEVICE_COMMANDS)
        for text, address in [
            ("email sam", False),
            ("email sam@example.com", True),
            ("email sam@example.com, about lunch", True),
            ("email sam@example about lunch", False),  # no dot after the @: a name
            ("email @example.com", False),
        ]:
            with self.subTest(text):
                match = m.match(text, "compose.email")
                self.assertEqual(not address, m.accepted(match))
                self.assertEqual(address, m.accepted(m.match(text, "compose.email.address")))
        self.assertFalse(m.accepted(m.match("email 555 0100", "compose.email")))
        self.assertTrue(m.accepted(m.match("email", "compose.email")))
        self.assertFalse(m.accepted(m.match("email", "compose.email.address")))

    def test_drafts_go_to_names_and_numbers_to_command_text(self):  # DraftMessageCommand.match
        m = english(**DEVICE_COMMANDS)
        self.assertFalse(m.accepted(m.match("draft a text to +1 555 0100 saying hi", "compose.message")))
        self.assertTrue(m.accepted(m.match("draft a text to mom saying hi", "compose.message")))

    def test_contacts_are_names_not_numbers(self):
        m = english(**DEVICE_COMMANDS)
        self.assertFalse(m.accepted(m.match("call 555 0100", "command.call.contact")))
        self.assertTrue(m.accepted(m.match("call sam", "command.call.contact")))


if __name__ == "__main__":
    unittest.main()
