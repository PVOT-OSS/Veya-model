# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# English. Code names meanings; this file holds the words. See Lexicon.kt for the format.

# ---------------------------------------------------------------------------------------------
# Words dropped before anything is matched
# ---------------------------------------------------------------------------------------------

[words utterance.filler]   # dropped anywhere
please | could you | can you | would you | i want to | i'd like to

[words utterance.wake]   # dropped only at the start, so names like Veya survive
hey veya | ok veya | okay veya | veya

[values number]
zero = 0
one = 1
two = 2
three = 3
four = 4
five = 5
six = 6
seven = 7
eight = 8
nine = 9
ten = 10
eleven = 11
twelve = 12
thirteen = 13
fourteen = 14
fifteen = 15
sixteen = 16
seventeen = 17
eighteen = 18
nineteen = 19
a = 1
an = 1
half = 0.5
couple = 2
a couple = 2
a couple of = 2

[values number.scale]
hundred = 100
thousand = 1000
million = 1000000
billion = 1000000000

[words number.and]   # "two hundred and five"
and

[values number.tens]
twenty = 20
thirty = 30
forty = 40
fifty = 50
sixty = 60
seventy = 70
eighty = 80
ninety = 90

[values duration.unit]   # seconds
second = 1
seconds = 1
sec = 1
secs = 1
s = 1
minute = 60
minutes = 60
min = 60
mins = 60
m = 60
hour = 3600
hours = 3600
hr = 3600
hrs = 3600
h = 3600
day = 86400
days = 86400
d = 86400

[words duration.joiner]
and | for

[values duration.fraction]   # a part of the unit that follows
quarter = 0.25
a quarter = 0.25
half = 0.5
a half = 0.5

[words duration.fraction.link]
of | an | a

[words duration.and.half]   # after a unit: "two hours and a half"
a half

[words time.filler]
at | on | for | by | the | this | o'clock | oclock | in the

[words time.relative]   # "in 10 minutes"
in

[words time.next]   # "next friday"
next

[values time.day]   # days from today
today = 0
tonight = 0
tomorrow = 1
day after tomorrow = 2
the day after tomorrow = 2

[values time.meridiem]   # 0 before noon, 1 after
am = 0
a.m. = 0
a.m = 0
pm = 1
p.m. = 1
p.m = 1

[values time.part]   # 0 before noon, 1 after
morning = 0
afternoon = 1
evening = 1
night = 1
tonight = 1

[values time.fixed]   # hour of the day
noon = 12
midday = 12
midnight = 0

[values time.fraction]   # minutes, with time.past or time.to
half = 30
quarter = 15

[words time.past]
past | after

[words time.to]
to | before

[values month]   # extra short forms; full names come from the platform
sept = 9

[values weekday]   # extra short forms; full names come from the platform
tues = 2
thur = 4
thurs = 4

[intent device.battery]
0.95 ((what's|what is|how much|show|check)( is)? )?((my|the) )?(phone )?battery( (level|percentage|status|life|charge))?( (left|remaining|now))?
0.95 how much (charge|battery)( do i have| is)?( left)?
0.95 (is )?(my |the )?(phone|battery) (charged|full)( enough)?
0.95 how (full|charged) is (my |the )?(phone|battery)
0.9 (how much )?(juice|power|charge)( do i have| is there| have i got)? (left|remaining)( on (my |the )?phone)?
0.95 (find|search for|look up)( my| the)?( phone)? battery (level|percentage|status|life|charge)
0.7 .*\bbattery\b.*

[words torch.light]
flashlight | flash light | torch

[intent device.torch.on]
0.95 (turn|switch) on (the )?<torch.light>
0.95 (turn|switch) (the )?<torch.light> on
0.9 <torch.light> on
0.9 (enable|start) (the )?<torch.light>

[intent device.torch.off]
0.95 (turn|switch) off (the )?<torch.light>
0.95 (turn|switch) (the )?<torch.light> off
0.9 <torch.light> off
0.9 (disable|stop) (the )?<torch.light>

[intent device.info]
0.95 (show )?(my )?(device|phone) (info|information|details)
0.95 what (phone|device) is this
0.9 ((what|which) )?android version( is this| am i on| do i have)?

[words device.find.app]   # app names that locate, ring or lock a lost phone
find hub | find my device | find my mobile | find my phone

[intent device.find]   # opens one of those apps; never a search of this phone for "phone"
0.95 (find|locate|track)( my)? (phone|device|mobile)
0.95 (where is|where's) my (phone|device|mobile)
0.9 (i )?(lost|can't find|cannot find) my (phone|device|mobile)

[intent time.now]
0.95 what time is it( now| right now)?
0.95 ((what's|what is|tell me) )?(the )?(current )?time( now| right now)?

[intent date.today]
0.95 ((what's|what is|tell me) )?(the |today's )?date( today)?
0.95 what day is (it|today)( today)?
0.9 what's today

[intent app.open]   # "start" sits lower so "start the torch" and "start an email …" keep theirs
0.8 (open|launch|run)( the)?( {app})?( app)?
0.7 start( the)?( (?!battery\b){app})?( app)?

# App Actions other apps declare, one section per built-in intent. A slot is named after the
# intent's parameter without dots ("exercise.name" is {exerciseName}); <capability.app> holds the
# apps that declare the intent. Without an app named, a phrase sits below Veya's own.
[words capability.link]   # joins an app's own example request to the app's name
in | on | with | using

[intent actions.intent.START_EXERCISE]
0.9 (start|begin|track)( a| an| my)?( {exerciseName})? (workout|session|exercise|activity) (in|on|with|using) {app=<capability.app>}( app)?
0.9 (start|begin|track)( a| an| my)? {exerciseName} (in|on|with|using) {app=<capability.app>}( app)?
0.7 (start|begin)( a| an| my) {exerciseName=\S+}( workout| session)?

[intent actions.intent.STOP_EXERCISE]
0.9 (stop|end|finish)( my| the)?( {exerciseName})? (workout|session|exercise|activity) (in|on|with|using) {app=<capability.app>}( app)?
0.9 (stop|end|finish)( my| the)? {exerciseName} (in|on|with|using) {app=<capability.app>}( app)?
0.7 (stop|end|finish) my {exerciseName=\S+}( workout| session)?

[intent actions.intent.PAUSE_EXERCISE]
0.9 pause( my| the)?( {exerciseName})? (workout|session|exercise|activity) (in|on|with|using) {app=<capability.app>}( app)?
0.9 pause( my| the)? {exerciseName} (in|on|with|using) {app=<capability.app>}( app)?
0.7 pause my {exerciseName=\S+}( workout| session)?

[intent actions.intent.CREATE_MESSAGE]   # only with the app named; without it Veya's own texting runs
1 (text|message|send a (text|message) to|write to) {messageRecipientName} <command.app.link> {app=<capability.app>}( app)?( <text.body.lead> {messageText})?
1 (text|message|send a (text|message) to|write to) {messageRecipientName} <text.body.lead> {messageText} <command.app.link> {app=<capability.app>}( app)?
1 <command.app.link> {app=<capability.app>},? (text|message|write to) {messageRecipientName}( <text.body.lead> {messageText})?

[intent actions.intent.CREATE_CALL]   # only with the app named; without it Veya's own calling runs
1 (call|ring|phone|video call|voice call) {callParticipantName} <command.app.link> {app=<capability.app>}( app)?
1 <command.app.link> {app=<capability.app>},? (call|ring|video call|voice call) {callParticipantName}

[intent actions.intent.OPEN_APP_FEATURE]   # <capability.inventory.feature> holds the features apps list
0.95 (open|show|show me|go to|take me to)( the| my)? {feature=<capability.inventory.feature>}( page| screen| tab| section)? (in|on) {app=<capability.app>}( app)?
0.95 (open|launch) {app=<capability.app>}( app)? (to|and (open|show|go to))( the| my)? {feature=<capability.inventory.feature>}( page| screen| tab| section)?

[intent actions.intent.GET_THING]   # above Veya's own "search my app for", so the app's search wins
0.95 (search for|search|find|look up|look for) {thingName} (in|on|with|using) {app=<capability.app>}( app)?
0.95 (search|look in|search in) {app=<capability.app>}( app)? for {thingName}

# Shortcuts other apps declare; <shortcut.label> and <shortcut.app> are filled at runtime.
# A label alone sits below Veya's own phrases, so "battery" or "wifi" keep theirs.
[intent app.shortcut]
0.9 {label=<shortcut.label>} (in|on|with|using|from) {app=<shortcut.app>}( app)?
0.9 (open |use |launch )?{app=<shortcut.app>}( app)?( and| to)? {label=<shortcut.label>}
0.7 (open )?{label=<shortcut.label>}

[intent settings.open]
0.95 ((open|show|go to) )?(the )?(system )?settings
0.95 ((open|show|go to) )?(the )?{page=<pages>} settings
0.8 (open|show|go to) (the )?{page=<pages>}( page)?

[words settings.page.wifi]
wifi | wi-fi | wi fi
[words settings.page.bluetooth]
bluetooth
[words settings.page.display]
display | screen | brightness
[words settings.page.sound]
sound | volume
[words settings.page.battery]
battery | battery saver
[words settings.page.location]
location | gps
[words settings.page.notifications]
notification | notifications
[words settings.page.apps]
app | apps | application
[words settings.page.storage]
storage
[words settings.page.security]
security | privacy
[words settings.page.accessibility]
accessibility
[words settings.page.date]
date | time | date and time
[words settings.page.language]
language | languages
[words settings.page.network]
network | internet | mobile data | data usage
[words settings.page.airplane]
airplane | airplane mode | flight mode

# ---------------------------------------------------------------------------------------------
# What connected apps share
# ---------------------------------------------------------------------------------------------

[words vocabulary.filler]
any | show | show me | find | list | get | give me | search | search for | do i have | do i have any | are there | are there any | what are | what are my | my | all | all my | the | latest | recent | what's on | whats on | what is on | what's in | whats in | what is in | read | read me | tell me

[words vocabulary.link]
from | by | with | about | for | named | called | mentioning | containing | on | of

[words vocabulary.message]   # types that read as messages
messages | message | texts | text

# <types> and <flags> are the words connected apps teach Veya at runtime.
[intent context.vocabulary]
0.95 (?:<vocabulary.filler> )*(?:{flag=<flags>} )?{type=<types>}(?: <vocabulary.link> {subject})?(?: in (?:my )?{app=[\p{L}\p{N} ]+?}(?: app)?)?
0.95 (?:search|look in|find in) (?:my )?{type=<types>} for {subject=.+}

[intent context.vocabulary.messages]
0.95 what did {subject} (?:say|send|text|write)(?: me)?
0.95 (?:<vocabulary.filler> )*{flag=<flags>}

# What the connected apps told Veya just happened. {app} names an app, or a person a signal
# mentions: "anything new from sam".
[words signals.new]
what's new | whats new | what is new | anything new | is there anything new | any news | any updates | what did i miss | what have i missed

[intent context.signals]
0.95 <signals.new>
0.95 <signals.new> (?:in|from|on|with) (?:my |the )?{app=[\p{L}\p{N} ]+?}(?: app)?
0.9 what happened (?:in|on) (?:my |the )?{app=[\p{L}\p{N} ]+?}(?: app)?

# ---------------------------------------------------------------------------------------------
# Commands handed to other apps. {subject} may end by naming the app: "… in Organic Maps".
# ---------------------------------------------------------------------------------------------

[words command.app.link]
in | on | with | using | via | through

[intent command.app]   # how a subject names an app; tried in this order
1 {rest=.+} <command.app.link> (?:the )?{app=.+?}(?: app)?
1 {rest=.+?} <command.app.link> (?:the )?{app=.+?}(?: app)?
1 <command.app.link> (?:the )?{app=.+?}(?: app)?

[intent command.timer]
0.95 (set|start|create|make|add|put)( me)?( a| an)? timer   # first: equal confidence keeps the earlier phrase
0.95 (set|start|create|make|add|put)( me)?( a| an)? timer( for)? {subject}
0.95 (set|start|create|make|add|put)( me)?( a| an)? {subject} timer
0.9 timer( for)? {subject}
0.9 {subject} timer
0.9 count ?down( from)? {subject}

[intent command.alarm]
0.95 (set|create|make|add|put)( me)?( an| a)? alarm
0.95 (set|create|make|add|put)( me)?( an| a)? alarm( for| at)? {subject}
0.95 wake me( up)?( at| by| for)? {subject}
0.9 alarm( for| at)? {subject}

[intent command.alarms]
0.95 (show|open|list|see|check)( me)?( my| the| all( of)?( my)?)? alarms( {subject})?
0.9 (what|which) alarms( do i have| are set| have i set)( {subject})?

[intent command.map]
0.9 (navigate|directions|get directions|give me directions|show me the way)
0.9 (get |give me |show me |find )?(the )?directions (to|for) {subject}
0.9 navigate( me)? to {subject}
0.9 take me to {subject}
0.9 how (do i|can i|to) get to {subject}
0.9 (show|find|search for|look up)( me)? {subject} on (the |a )?map
0.9 (show|find|search for)( me)? {subject} (near me|nearby)
0.9 where is {subject} on the map

[intent command.web]
0.95 (search the web|search online|web search|search the internet|google something)
0.95 search (the )?(web|internet|online) for {subject}
0.95 (search for|search|look up) {subject} (online|on the web|on the internet|on google)
0.95 search google for {subject}
0.95 web search( for)? {subject}
0.9 google {subject}

[intent command.play]
0.84 play( something)?
0.84 play( me)? {subject}
0.84 listen to {subject}

[intent command.link]
0.95 (open|visit|go to) (a )?(link|website|web address|web page|url|site)
0.95 (open|go to|visit|browse to|load) {subject=(?:https?://)?(?:[\p{L}\p{N}-]+\.)+\p{L}{2,}(?::\d+)?(?:[/?#]\S*)?(?: .+)?}
0.9 {subject=(?:https?://)?(?:[\p{L}\p{N}-]+\.)+\p{L}{2,}(?::\d+)?(?:[/?#]\S*)?}

[intent command.photo]
0.95 (take|snap|capture|shoot)( me)?( a| an| some)? (photo|photos|picture|pictures|pic|pics|selfie|snapshot)( {subject})?

[intent command.video]
0.95 (record|take|shoot|film|capture|make)( me)?( a| some)? (video|videos|clip)( {subject})?

[intent command.audio]
0.95 record( some| an| a| my)? (voice recording|voice memo|voice note|audio|sound|voice|memo)( {subject})?   # longest first
0.92 start( a| an)?( voice| audio| sound)? recording( {subject})?

[intent command.event]
0.95 (add|create|schedule|make|new)( an| a)? (event|meeting|appointment)( to (my |the )?calendar)?
0.95 (add|put|schedule|create|make)( an| a)?( event| meeting| appointment)?( called| named| for)? {subject} (to|in|on|into) (my |the )?calendar
0.9 (add|schedule|create|make|plan|book)( an| a)? (event|meeting|appointment)( called| named| for)? {subject}
0.85 (add|schedule|plan|book) (?!(?:an? |the |my )?<event.not.title>\b){subject}

[words event.not.title]   # "add an alarm for 7am" is an alarm, not an event called "an alarm"
alarm | alarms | timer | timers

[intent command.call]
0.95 (call|dial)( a number| someone| somebody| anyone| anybody| a contact)?
0.95 (call|dial|ring|phone) {subject=\+?[\d(][\d ()-]*\d(?: .+)?}

[words call.not.contact]   # "call someone" asks who; "phone battery left" is about the phone
someone | somebody | anyone | anybody | a number | a contact | number | contact
battery | info | information | details | settings | storage | version | full | charged
me

[intent command.call.contact]   # a name, not a number: needs the phone's contacts
0.9 (call|ring|phone|dial) (?!<call.not.contact>\b){subject}

[intent command.text.contact]
0.9 (text|message|sms)( to)? {subject}
0.9 send (a )?(text|message|sms) to {subject}

[words text.body.lead]   # "text mom saying running late"
saying | that says | that | with

[intent command.text]
0.95 (text|message|sms)( to)? {number=\+?[\d(][\d ()-]*\d}(?:( saying| that says| that| with)?:? {subject})?
0.95 send (a )?(text|message|sms) to {number=\+?[\d(][\d ()-]*\d}(?:( saying| that says| that| with)?:? {subject})?

# ---------------------------------------------------------------------------------------------
# Built-in answers: arithmetic. Symbols (+ - × ÷ * / ^ % ( )) work in every language.
# ---------------------------------------------------------------------------------------------

[words math.plus]   # not "add": that word starts calendar and contact commands
plus
[words math.minus]
minus | less | take away
[words math.times]
times | multiplied by | x
[words math.divide]
divided by | over
[words math.power]
to the power of | to the power | raised to the power of | raised to
[words math.percent]
percent | per cent
[words math.of]
of
[words math.root]
square root of | root of | sqrt
[words math.squared]
squared
[words math.cubed]
cubed
[words math.filler]
the

[intent math.calculate]
0.95 (what's|what is|whats|calculate|compute|how much is|work out|solve|evaluate)( the)? {subject}
0.7 {subject}

# ---------------------------------------------------------------------------------------------
# Built-in answers: unit conversions. Each value is the unit's size in its kind's base unit.
# ---------------------------------------------------------------------------------------------

[values unit.length]   # metres
mm = 0.001
millimeter = 0.001
millimeters = 0.001
millimetre = 0.001
millimetres = 0.001
cm = 0.01
centimeter = 0.01
centimeters = 0.01
centimetre = 0.01
centimetres = 0.01
m = 1
meter = 1
meters = 1
metre = 1
metres = 1
km = 1000
kilometer = 1000
kilometers = 1000
kilometre = 1000
kilometres = 1000
inch = 0.0254
inches = 0.0254
ft = 0.3048
foot = 0.3048
feet = 0.3048
yd = 0.9144
yard = 0.9144
yards = 0.9144
mi = 1609.344
mile = 1609.344
miles = 1609.344
nautical mile = 1852
nautical miles = 1852

[values unit.mass]   # kilograms
mg = 0.000001
milligram = 0.000001
milligrams = 0.000001
g = 0.001
gram = 0.001
grams = 0.001
kg = 1
kilo = 1
kilos = 1
kilogram = 1
kilograms = 1
tonne = 1000
tonnes = 1000
oz = 0.028349523125
ounce = 0.028349523125
ounces = 0.028349523125
lb = 0.45359237
lbs = 0.45359237
pound = 0.45359237
pounds = 0.45359237
stone = 6.35029318
stones = 6.35029318

[values unit.volume]   # litres
ml = 0.001
milliliter = 0.001
milliliters = 0.001
millilitre = 0.001
millilitres = 0.001
cl = 0.01
dl = 0.1
l = 1
liter = 1
liters = 1
litre = 1
litres = 1
tsp = 0.00492892159375
teaspoon = 0.00492892159375
teaspoons = 0.00492892159375
tbsp = 0.01478676478125
tablespoon = 0.01478676478125
tablespoons = 0.01478676478125
fl oz = 0.0295735295625
fluid ounce = 0.0295735295625
fluid ounces = 0.0295735295625
cup = 0.2365882365
cups = 0.2365882365
pint = 0.473176473
pints = 0.473176473
quart = 0.946352946
quarts = 0.946352946
gal = 3.785411784
gallon = 3.785411784
gallons = 3.785411784

[values unit.area]   # square metres
square meter = 1
square meters = 1
square metre = 1
square metres = 1
sq m = 1
square kilometer = 1000000
square kilometers = 1000000
square kilometre = 1000000
square kilometres = 1000000
sq km = 1000000
square foot = 0.09290304
square feet = 0.09290304
sq ft = 0.09290304
square mile = 2589988.110336
square miles = 2589988.110336
acre = 4046.8564224
acres = 4046.8564224
hectare = 10000
hectares = 10000
ha = 10000

[values unit.speed]   # kilometres per hour
km/h = 1
kmh = 1
kph = 1
kilometers per hour = 1
kilometres per hour = 1
mph = 1.609344
miles per hour = 1.609344
m/s = 3.6
meters per second = 3.6
metres per second = 3.6
knot = 1.852
knots = 1.852

[values unit.data]   # bytes
bit = 0.125
bits = 0.125
byte = 1
bytes = 1
kb = 1000
kilobyte = 1000
kilobytes = 1000
mb = 1000000
megabyte = 1000000
megabytes = 1000000
gb = 1000000000
gigabyte = 1000000000
gigabytes = 1000000000
tb = 1000000000000
terabyte = 1000000000000
terabytes = 1000000000000
kib = 1024
mib = 1048576
gib = 1073741824

[values unit.time]   # seconds
second = 1
seconds = 1
sec = 1
secs = 1
minute = 60
minutes = 60
min = 60
mins = 60
hour = 3600
hours = 3600
hr = 3600
hrs = 3600
day = 86400
days = 86400
week = 604800
weeks = 604800
year = 31536000
years = 31536000

[values unit.temperature.zero]   # the unit's reading at 0 °C
c = 0
°c = 0
celsius = 0
degrees celsius = 0
centigrade = 0
f = 32
°f = 32
fahrenheit = 32
degrees fahrenheit = 32
k = 273.15
kelvin = 273.15

[values unit.temperature.degree]   # the unit's degrees per 1 °C
c = 1
°c = 1
celsius = 1
degrees celsius = 1
centigrade = 1
f = 1.8
°f = 1.8
fahrenheit = 1.8
degrees fahrenheit = 1.8
k = 1
kelvin = 1

[words convert.to]
to | in | into | as

[intent math.convert]
0.95 (convert|change) {source} <convert.to> {target}
0.95 how (many|much) {target} (are |is )?(there )?in {source}
0.9 (what's|what is|whats) {source} <convert.to> {target}
0.9 {source} <convert.to> {target}

# ---------------------------------------------------------------------------------------------
# Built-in answers: dates
# ---------------------------------------------------------------------------------------------

[words date.filler]
the | of | on

[values date.named]   # month × 100 + day
christmas = 1225
christmas day = 1225
christmas eve = 1224
new year = 101
new year's day = 101
new years day = 101
new year's eve = 1231
new years eve = 1231
halloween = 1031
valentine's day = 214
valentines day = 214

[words date.ordinal]   # 1st, 2nd, 3rd, 25th
st | nd | rd | th

[values date.unit.days]
day = 1
days = 1
week = 7
weeks = 7
fortnight = 14
fortnights = 14

[values date.unit.months]
month = 1
months = 1
year = 12
years = 12

[words date.in]
in

[words date.after]
from now | from today | later | after today | hence

[words date.before]
ago | before today

[intent date.until]
0.95 how many (days|weeks|sleeps)( are)?( there)?( left)? (until|till|til|to|before) {subject}
0.95 how long( is it| is there)? (until|till|til|to|before) {subject}
0.95 (days|time) (until|till|left until|to) {subject}

[intent date.which]
0.95 what (date|day)( of the week)?( is it| will it be| was it| is| was| falls on)? {subject}
0.95 when is {subject}

[intent calendar.next]
0.95 (what's|what is|when is|when's)( my)? next (meeting|event|appointment|call)
0.95 (my )?next (meeting|event|appointment)
0.95 what's next on my (calendar|schedule|agenda)

[intent calendar.day]
0.95 (what's|what is) on my (calendar|schedule|agenda)( {subject})?
0.95 (show|check)( me)? my (calendar|schedule|agenda)( for)?( {subject})?
0.95 what do i have( on)? {subject}
0.95 (am i|are we) (free|busy) {subject}
0.9 (my )?(calendar|schedule|agenda) {subject}

# ---------------------------------------------------------------------------------------------
# Small talk: whole-sentence matches only, so "hi, set a timer" still reaches the timer
# ---------------------------------------------------------------------------------------------

[words talk.name]
veya | there | buddy | friend

[intent talk.greeting]
0.95 (hi+|hey+|hello+|hel+o+|hiya|howdy|yo+|sup|good (morning|afternoon|evening|day)|greetings)( <talk.name>)?
0.9 (what's up|whats up|wassup)( <talk.name>)?

[intent talk.thanks]
0.95 (thanks|thank you|thx|ty|cheers|thanks a lot|thank you so much|much appreciated)( <talk.name>)?
0.9 (great|awesome|perfect|nice|cool|ok thanks|okay thanks)

[intent talk.identity]
0.95 (who|what) are you
0.95 (what's|what is) your name
0.95 (who made you|who built you|who created you)
0.9 (are you|is this) (a bot|an ai|a robot|human)

[intent talk.help]   # "can you" is a filler, so "what can you do" arrives as "what do"
0.95 (help|help me|what do|what can you do|what do you do|what can i (ask|say)|how do (you|i) (work|use you|use this))
0.95 (show me )?(what|which) (commands|things)( (can|do) (you|i))? (do|use|say)

[intent talk.wellbeing]
0.95 (how are you|how're you|how are you doing|how's it going|how is it going|you ok|you good)( <talk.name>)?

[intent talk.goodbye]
0.95 (bye+|goodbye|good night|see you|see ya|later|cya)( <talk.name>)?

[words talk.wow]
wow | damn | dang | omg | oh wow | whoa | man | haha | lol

[words talk.very]
so | really | very | pretty | super | crazy | insanely | quite | too

[words talk.you.are]
you are | you're | youre | ur | u r | u are | you r

[words talk.praise]
fast | quick | smart | clever | awesome | amazing | great | good | cool | the best | brilliant | helpful
fantastic | incredible | impressive | genius | a genius | nice | sweet | wonderful | perfect | lit | fire

[words talk.fault]
slow | dumb | stupid | useless | bad | wrong | annoying | broken | terrible | the worst | not helpful
not smart | not good | confusing

[intent talk.compliment]
0.9 (<talk.wow> )*<talk.you.are>( (<talk.very>))* <talk.praise>( <talk.name>)?
0.9 (<talk.wow> )*(you|u) (process|work|respond|answer|reply|think|are working|run)( (things|stuff|everything))?( (<talk.very>))* (fast|quick|quickly|well|great|nicely)
0.9 (<talk.wow> )*(that was|that's|thats|this is|it's|its)( (<talk.very>))* (fast|quick|impressive|amazing|awesome|brilliant|great|cool)
0.95 (<talk.wow> )*(good|great|nice|awesome) (job|work|one)( <talk.name>)?
0.95 well done( <talk.name>)?
0.9 (i )?love (you|this|it|veya)( <talk.name>)?
0.9 (<talk.wow> )*(you rock|you're the best|best assistant ever|i like you)

[intent talk.complaint]
0.9 (<talk.wow> )*<talk.you.are>( (<talk.very>))* <talk.fault>
0.9 (that's|that is|thats|this is|it's|its)( (<talk.very>))* (wrong|not (right|it|what i (meant|asked|wanted)))
0.9 (you|u) (suck|got it wrong|don't understand|dont understand|never understand)( me)?
0.9 (that's|thats|that is|you're|youre) not helpful

# ---- A request nothing matched that has one of these reads as conversation, not a missed command:
# Veya answers it warmly (or hands it to the writer) instead of "I didn't catch that"
[words talk.conversation]
i feel | i'm feeling | im feeling | i am feeling | i'm so | im so | i am so
i'm sad | i'm bored | i'm lonely | i'm tired | i'm happy | i'm stressed | i'm scared | i'm worried
im sad | im bored | im lonely | im tired | im happy | im stressed | im scared | im worried
do you | are you | have you ever | what do you think | what's your favorite | what's your favourite
what is your favorite | what is your favourite | tell me about yourself | tell me something
can we talk | let's talk | lets talk | talk to me | let's chat | lets chat | chat with me
how was your | how's your | how is your | i love | i hate | i miss | i wish | i think
meaning of life | lol | haha | hehe | lmao

# ---- Open-ended writing, answered by the optional writer model (the understanding model also
# hands it requests nothing else fits). The whole request goes to the writer.
[words writer.kind]
poem | haiku | limerick | story | short story | bedtime story | joke | song | rap | riddle | toast | speech | tagline | slogan | caption | pun

[words writer.verb]
write | compose | make up | come up with | create | invent

[intent writer.answer]
0.9 {subject=<writer.verb>(?: me| us)?(?: a| an| some| another)? <writer.kind>s?(?: .+)?}
0.9 {subject=tell me (?:a|an|another|some) (?:joke|story|bedtime story|riddle|pun|fun fact)s?(?: .+)?}

# ---- Search everything on the phone: apps, settings, contacts, calendar, connected apps

[words search.everywhere]
phone | device | everything | everywhere

[words search.article]   # dropped before what to look for: "find my notes" looks for "notes"
my | the | a | an

[words search.source.apps]   # "search my <word> for" narrows the search to one place
apps | applications
[words search.source.settings]
settings
[words search.source.contacts]
contacts | people
[words search.source.calendar]
calendar | events | agenda | schedule

# <scopes> are the search.source.* words; {app} may also name a connected app, never "for …".
# <pages> are the settings.page.* words: "search for battery" is a search, not a battery question.
# A request without anything to look for ("search my phone") asks what to search for.
[intent search.phone]
0.9 (search|look through|look in|go through) (my |the )?<search.everywhere> for {query=.+}
0.9 (search|look through|look in|go through) (my |the )?<search.everywhere>( for)?
0.9 (search for|search|find|look up|look for) (<search.article> )?{query=.+?} (on|in) (my |the )?<search.everywhere>
0.85 (search for|search|find|look up|look for) (<search.article> )?{query=.+?} in (my |the )?{app=<scopes>}
0.85 (search for|search|find|look up|look for) {query=<pages>}( settings)?
0.8 (search|look in|find in) (my )?{app=(?!for )[\p{L}\p{N} ]+?} for {query=.+}
0.8 (search for|search|find|look up|look for) (<search.article> )?{query=.+?} in (my |the )?{app=[\p{L}\p{N} ]+?}( app)?
0.8 (search for|search|find|look up|look for)
0.75 (search|find|look up)( for)? (<search.article> )?{query}

# ---- Summaries: pasted text, or what connected apps share

[words summary.stop]   # words that say little about what a text is about
a | an | the | and | or | but | nor | so | yet | if | then | than | that | this | these | those
i | me | my | mine | myself | we | us | our | ours | you | your | yours | he | him | his | she
her | hers | it | its | they | them | their | theirs | what | which | who | whom | whose
am | is | are | was | were | be | been | being | have | has | had | having | do | does | did
doing | will | would | shall | should | can | could | may | might | must | ought
i'm | i've | i'll | i'd | you're | you've | you'll | you'd | he's | she's | it's | we're
we've | we'll | they're | they've | they'll | that's | there's | here's | what's | let's
don't | doesn't | didn't | isn't | aren't | wasn't | weren't | won't | wouldn't | can't
cannot | couldn't | shouldn't | haven't | hasn't | hadn't
of | in | on | at | by | for | with | about | against | between | into | through | during
before | after | above | below | to | from | up | down | out | off | over | under | again
further | once | here | there | when | where | why | how | all | any | both | each | few
more | most | other | some | such | no | not | only | own | same | too | very | just | also
as | until | while | because | s | t | now | ever | even | still | much | many | well
really | quite | rather | like | get | got | one | ok | okay | oh | yes | yeah

[words summary.abbreviation]   # a dot after these doesn't end a sentence
mr | mrs | ms | dr | prof | sr | jr | st | vs | etc | e.g | i.e | approx | fig | inc | ltd

[words summary.verb]
summarize | summarise | sum up | tl;dr | tldr | recap | condense

[words summary.kind]   # "condense this article: …": what the pasted text is, not part of it
article | text | passage | paragraph | story | essay | document | page | post | thread | email
message | note | report | letter

[intent summary.text]   # the text follows; bare phrases first so they ask for it
# "the gist of" is one group so that "the" and "of" alone don't make a request look close
0.8 <summary.verb>(?: (?:this|that|it|the following|for me))*
0.8 <summary.verb>(?: for me)? (?:this|that|the) <summary.kind>(?: for me)?
0.8 (?:give me |what's |what is |tell me )?(?:the gist|the short version|the summary)(?: of(?: (?:this|that|it|the following))?)?
# a kind word only before a colon, so pasted text that starts with "Article …" keeps it
0.8 <summary.verb>(?: for me)?(?: (?:this|that|the))? <summary.kind>(?: for me)?: {text=.+}
0.8 (?:give me |what's |what is |tell me )?(?:the gist of|the short version of|the summary of)(?: (?:this|that|the))? <summary.kind>: {text=.+}
# one request word at most, so pasted text that starts with "This …" keeps it
0.8 <summary.verb>(?: for me)?(?: (?:this|that|the following))?(?: for me)?:? {text=.+}
0.8 (?:give me |what's |what is |tell me )?(?:the gist of|the short version of|the summary of)(?: (?:this|that|the following))?:? {text=.+}

# <types> and <flags> are the words connected apps teach Veya, as in context.vocabulary.
[intent summary.context]   # a colon starts pasted text, never a subject
0.95 <summary.verb>(?: <vocabulary.filler>)*(?: {flag=<flags>})? {type=<types>}(?: <vocabulary.link> {subject=[^:]+?})?(?: in (?:my )?{app=[\p{L}\p{N} ]+?}(?: app)?)?
0.95 (?:give me |what's |what is |tell me )?(?:the gist of|the short version of|the summary of)(?: <vocabulary.filler>)*(?: {flag=<flags>})? {type=<types>}(?: <vocabulary.link> {subject=[^:]+?})?(?: in (?:my )?{app=[\p{L}\p{N} ]+?}(?: app)?)?

[intent summary.context.messages]
0.95 <summary.verb>(?: <vocabulary.filler>)* {flag=<flags>}
0.95 <summary.verb> what {subject} (?:said|sent|wrote)(?: me)?

# ---------------------------------------------------------------------------------------------
# ---- Composing: emails, message drafts and quick replies. Veya opens the app with the text
# ready; nothing is sent without the user.
# ---------------------------------------------------------------------------------------------

[words compose.body.lead]   # "email sam saying …": dropped before the text
saying | that says | to say | that

[intent compose.email]   # {to} is a contact's name or an address; "email from sam" is a search
# "about lunch to say hi" says what to write, not to whom
0.95 (?:email|e-mail|mail)
0.95 (?:email|e-mail|mail)(?: to)? (?!(?:to|from|about|regarding|re) ){to}(?: (?:about|regarding|re) {about})?(?: (?:saying|that says|to say|that):? {body})?
0.9 (?:email|e-mail|mail) (?:about|regarding|re) {about} (?!<compose.body.lead>\b)to {to}
0.9 (?:email|e-mail|mail) (?:about|regarding|re) {about}(?: (?:saying|that says|to say|that):? {body})?
0.95 (?:write|draft|compose|send|start|create)(?: me)?(?: an?| the)? (?:email|e-mail|mail)(?: message)?
0.95 (?:write|draft|compose|send|start|create)(?: me)?(?: an?| the)? (?:email|e-mail|mail)(?: message)? to {to}(?: (?:about|regarding|re) {about})?(?: (?:saying|that says|to say|that):? {body})?
0.9 (?:write|draft|compose|send|start|create)(?: me)?(?: an?| the)? (?:email|e-mail|mail)(?: message)? (?:about|regarding|re) {about} (?!<compose.body.lead>\b)to {to}
0.9 (?:write|draft|compose|send|start|create)(?: me)?(?: an?| the)? (?:email|e-mail|mail)(?: message)? (?:about|regarding|re) {about}(?: (?:saying|that says|to say|that):? {body})?

[intent compose.message]   # a contact's name; asks for the words when they are missing
0.95 (?:draft|compose|write|prepare)(?: me)?(?: an?| the)? (?:text|message|sms|text message)
0.95 (?:draft|compose|write|prepare)(?: me)?(?: an?| the)? (?:text|message|sms|text message) (?:to|for) {to}(?: (?:saying|that says|to say|that):? {body})?

[intent command.text]   # drafts to a number
0.95 (?:draft|compose|write|prepare)(?: me)?(?: an?| the)? (?:text|message|sms|text message) (?:to|for) {number=\+?[\d(][\d ()-]*\d}(?:(?: saying| that says| to say| that)?:? {subject})?

[intent compose.reply]   # {to} is who sent the message, as the connected apps name them
# {body} is a reply the user already worded: "reply to sam saying ok"
0.95 (?:reply|respond|answer|write back)
0.95 (?:reply|respond|answer|write back) to {to} <compose.body.lead>:? {body}
0.95 (?:reply|respond|answer|write back) to {to}(?:'s(?:(?: last| latest| new)? (?:message|text))?)?
0.95 (?:what should|what can|what do|how should|how do|how can) i (?:reply|respond|answer|say|write|text)(?: back)? to {to}(?:'s(?:(?: last| latest| new)? (?:message|text))?)?
0.95 (?:suggest|give me|help me with|help me write)(?: a| an| some)? (?:reply|replies|response|responses|answer|answers) (?:to|for) {to}(?:'s(?:(?: last| latest| new)? (?:message|text))?)?
0.9 help me (?:reply|respond|answer) to {to}(?:'s(?:(?: last| latest| new)? (?:message|text))?)?
0.9 (?:reply|respond|answer) (?!(?:to|<reply.not.person>)\b)(?=\p{L}){to} <compose.body.lead>:? {body}
0.9 (?:reply|respond|answer) (?!(?:to|<reply.not.person>)\b)(?=\p{L}){to}

[words reply.not.person]   # "answer the call", "reply all": what follows isn't who wrote
the | a | an | my | this | that | it | me | all | everyone | back | with | yes | no
call | calls | phone | question | questions | email | emails | message | messages | text | texts
what | who | whom | why | how | when | where | which   # "answer what is 2 plus 2" is a question

# Cues in a message that pick the suggested replies when no on-device writer is loaded.
[words reply.cue.question.mark]   # anywhere in the message
? | ¿
[words reply.cue.question]   # at the start of the message
are you | do you | can you | could you | will you | would you | did you | have you | is it | is there | shall we | should we | want to | wanna | when | where | what | why | how | which | who
[words reply.cue.thanks]
thanks | thank you | thank u | thx | ty | cheers | appreciate it
[words reply.cue.sorry]
sorry | apologies | my bad | i apologise | i apologize
[words reply.cue.plans]
tonight | tomorrow | today | later | this evening | this weekend | weekend | meet | meet up | dinner | lunch | breakfast | coffee | drinks | party | movie | o'clock | free | plans | come over
[words reply.cue.greeting]   # at the start of the message
hi | hey | hello | good morning | good evening | morning | yo

# ---- What the on-device writer may add on its own. Everything else it capitalises (a name, a
# place) must be in the text it was given; summary.stop words are free too.

[words writer.free]
hi | hey | hello | dear | morning | evening | afternoon | good | great | thanks | thank | cheers
regards | best | kind | warm | warmly | wishes | sincerely | yours | love | take | care | soon
sure | yes | yep | nope | absolutely | definitely | certainly | course | sounds | perfect
fine | alright | cool | nice | lovely | awesome | wonderful | excellent | glad | happy | sorry
noted | understood | looking | forward | hope | see | talk | speak | catch | let | keep | feel
free | please | just | also | however | unfortunately | overall | summary | short | instead
maybe | perhaps | probably | actually | anyway | meanwhile | finally | additionally | otherwise
call | text | message | email | reply | send | bring | come | join | meet | remember | check
enjoy | stay | safe | congrats | congratulations | welcome | pm | fyi | asap | re

# ---------------------------------------------------------------------------------------------
# My information: the user's own card, and the people and places they name by relation
# ---------------------------------------------------------------------------------------------

[words me.possessive]   # "call my mom": dropped before a saved relation
my | our

[words me.field.name]   # "my name is …" and "call me …" fill the user's card, not a relation
name | full name | me

[words me.not.name]   # "call me back later" isn't a name
back | later | when | if | at | in | on | tomorrow | tonight | now | soon | please

[words me.field.phone]
number | phone number | mobile number | cell number | phone | mobile | cell

[words me.field.email]
email | email address | e-mail | e-mail address

[words me.not.relation]   # "my battery is low" is about the phone, not someone to remember
battery | wifi | wi-fi | bluetooth | internet | connection | signal | data | screen | storage
memory | torch | flashlight | alarm | timer | volume | location | camera | question | problem
what | who | where | when | which | how | why

[intent me.name]
0.95 (who am i|what's my name|what is my name|whats my name|do you know my name|do you know who i am|tell me my name)

[intent me.number]
0.95 (what's|what is|whats|tell me) my( own)?( phone| mobile| cell)? number

[intent me.email]
0.95 (what's|what is|whats|tell me) my( own)? (email|e-mail)( address)?

[intent me.relation]   # one to three words, so longer questions keep theirs
0.9 (who's|who is|tell me who's|tell me who is) my {relation=[\p{L}'-]+(?: [\p{L}'-]+){0,2}}
0.9 (tell me )?who my {relation=[\p{L}'-]+(?: [\p{L}'-]+){0,2}} is

[intent me.relation.save]   # {value} is who or where: a contact's name, a number or an address
0.95 remember( that)? {value} is my {relation=[\p{L}'-]+(?: [\p{L}'-]+){0,2}}
0.95 remember( that)? my {relation=[\p{L}'-]+(?: [\p{L}'-]+){0,2}} is( at)? {value}
0.9 remember( that)? {relation=[\p{L}'-]+(?: [\p{L}'-]+){0,2}} is (?!my )(at )?{value}
0.9 my (?!<me.not.relation>\b){relation=[\p{L}'-]+(?: [\p{L}'-]+){0,2}} is( at)? {value}
0.95 call {relation=me} (?!<me.not.name>\b){value=[\p{L}'-]+(?: [\p{L}'-]+)?}

# ---------------------------------------------------------------------------------------------
# Follow-ups: change the action Veya just ran. {value} goes in whichever detail its parsers read;
# any other slot names the detail it fills.
# ---------------------------------------------------------------------------------------------

[intent follow.up]
0.95 (?:make it|make that|change it to|change that to|set it to|set it for) {value}
0.95 (?:and|what about|how about) (?:for |on )?{value}
0.95 no,? {value} instead
0.95 no,? {value}
0.95 (?:instead|actually),? {value}
0.95 {value} instead
0.95 (?:say|saying|tell (?:him|her|them)) {body}

# ---------------------------------------------------------------------------------------------
# Action cards: how each built-in action reads to the on-device model. `says` is its name,
# `slot <name>: <kind>` the kind of one of its phrases' slots (text when not given), `example` a
# request that means it, with `{slot}` where a slot's value goes. Kinds: text, number, duration,
# time, date, person, place.
# ---------------------------------------------------------------------------------------------

[card device.battery]
says: Check the battery
example: what's my battery level
example: how much battery is left
example: battery percentage

[card device.torch.on]
says: Turn on the flashlight
example: turn on the flashlight
example: torch on
example: switch on the torch

[card device.torch.off]
says: Turn off the flashlight
example: turn off the flashlight
example: torch off
example: switch the flashlight off

[card device.info]
says: Show device info
example: show my phone info
example: which android version is this
example: what phone is this

[card device.find]
says: Find my phone
example: find my phone
example: where is my phone
example: i lost my phone

[card time.now]
says: Tell the time
example: what time is it
example: what's the time
example: current time

[card date.today]
says: Tell today's date
example: what's the date today
example: what day is it
example: today's date

[card app.open]
says: Open an app
example: open {app}
example: launch the {app} app
example: start {app}

[card settings.open]
says: Open a settings page
example: open {page} settings
example: go to {page}
example: open settings

[card context.vocabulary]
says: Look up something in your apps
example: show my {flag} {type}
example: {type} from {subject}
example: search my {type} for {subject}
example: {type} in {app}

[card context.signals]
says: Tell what's new in your apps
example: what's new
example: anything new from {app}
example: what did i miss
example: what happened in {app}

[card command.timer]
says: Set a timer
slot subject: duration
example: set a timer for {subject}
example: {subject} timer
example: count down from {subject}

[card command.alarm]
says: Set an alarm
slot subject: time
example: set an alarm for {subject}
example: wake me up at {subject}
example: alarm at {subject}

[card command.alarms]
says: Show alarms
slot subject: date
example: show my alarms
example: what alarms do i have
example: show my alarms {subject}

[card command.map]
says: Find a place on the map
slot subject: place
example: navigate to {subject}
example: directions to {subject}
example: show {subject} on the map

[card command.web]
says: Search the web
example: search the web for {subject}
example: google {subject}
example: look up {subject} online

[card command.play]
says: Play music
example: play {subject}
example: listen to {subject}
example: play something

[card command.link]
says: Open a website
example: open {subject}
example: go to {subject}
example: open a website

[card command.photo]
says: Take a photo
example: take a photo
example: take a selfie
example: snap a picture {subject}

[card command.video]
says: Record a video
example: record a video
example: film a clip
example: record a video {subject}

[card command.audio]
says: Record audio
example: record a voice note
example: start recording
example: record audio {subject}

[card command.event]
says: Add a calendar event
example: add an event
example: add {subject} to my calendar
example: schedule a meeting {subject}

[card command.call]
says: Call a number
slot subject: number
example: call {subject}
example: dial {subject}
example: call a number

[card command.call.contact]
says: Call a contact
slot subject: person
example: call {subject}
example: ring {subject}
example: phone {subject}

[card command.text.contact]
says: Text a contact
slot subject: person
example: text {subject}
example: message {subject}
example: send a text to {subject}

[card command.text]
says: Text a number
slot number: number
example: text {number} {subject}
example: send a text to {number} saying {subject}
example: draft a text to {number} saying {subject}

[card math.calculate]
says: Calculate
example: what's {subject}
example: calculate {subject}
example: how much is {subject}

[card math.convert]
says: Convert units
example: convert {source} to {target}
example: how many {target} in {source}
example: {source} in {target}

[card date.until]
says: Count the days until a date
slot subject: date
example: how many days until {subject}
example: how long until {subject}
example: days until {subject}

[card date.which]
says: Find the day of a date
slot subject: date
example: what day is {subject}
example: when is {subject}
example: what date will it be {subject}

[card calendar.next]
says: Show your next event
example: what's my next meeting
example: next appointment
example: what's next on my calendar

[card calendar.day]
says: Show your calendar for a day
slot subject: date
example: what's on my calendar {subject}
example: what do i have {subject}
example: am i free {subject}

[card talk.greeting]
says: Say hello
example: hi
example: hello veya
example: good morning

[card talk.thanks]
says: Say thanks
example: thanks
example: thank you so much
example: perfect

[card talk.identity]
says: Say who Veya is
example: who are you
example: what's your name
example: who made you

[card talk.help]
says: Show what Veya can do
example: help
example: what can i ask
example: how do i use this

[card talk.wellbeing]
says: Ask how Veya is
example: how are you
example: how's it going
example: you good

[card talk.goodbye]
says: Say goodbye
example: bye
example: good night
example: see you

[card talk.compliment]
says: Take a compliment
example: you're so fast
example: good job
example: that was quick

[card talk.complaint]
says: Hear that Veya got it wrong
example: you're useless
example: that's wrong
example: you don't understand

[card actions.intent.START_EXERCISE]
says: Start a workout
slot exerciseName: text
example: start a {exerciseName} workout
example: track my {exerciseName}
example: start a workout

[card actions.intent.STOP_EXERCISE]
says: Stop a workout
slot exerciseName: text
example: stop my {exerciseName}
example: end my workout
example: finish my {exerciseName} session

[card actions.intent.PAUSE_EXERCISE]
says: Pause a workout
slot exerciseName: text
example: pause my {exerciseName}
example: pause my workout
example: pause the {exerciseName} session

[card actions.intent.CREATE_MESSAGE]
says: Send a message in the app
slot messageRecipientName: person
slot messageText: text
example: message {messageRecipientName}
example: text {messageRecipientName} saying {messageText}
example: write to {messageRecipientName}

[card actions.intent.CREATE_CALL]
says: Call in the app
slot callParticipantName: person
example: call {callParticipantName}
example: video call {callParticipantName}
example: ring {callParticipantName}

[card actions.intent.OPEN_APP_FEATURE]
says: Open a part of the app
slot feature: text
example: open {feature}
example: show my {feature}
example: go to the {feature} page

[card actions.intent.GET_THING]
says: Search inside the app
slot thingName: text
example: search for {thingName}
example: find {thingName}
example: look up {thingName}

[card writer.answer]
says: Write something for you
slot subject: text
example: write me a poem about {subject}
example: tell me a joke
example: make up a bedtime story
example: write a toast for a wedding

[card search.phone]
says: Search your phone
example: search my phone for {query}
example: find {query} in my {app}
example: look up {query} on my phone

[card summary.text]
says: Summarize text
example: summarize {text}
example: tl;dr {text}
example: give me the gist of this: {text}

[card summary.context]
says: Summarize what your apps share
example: summarize my {flag} {type}
example: summarize {type} from {subject}
example: give me the gist of my {type}

[card compose.email]
says: Write an email
slot to: person
example: email {to} about {about}
example: write an email to {to} saying {body}
example: draft an email about {about}

[card compose.message]
says: Draft a text
slot to: person
example: draft a text to {to}
example: compose a message to {to} saying {body}
example: write a text for {to}

[card compose.reply]
says: Suggest replies
slot to: person
slot body: text
example: reply to {to}
example: reply to {to} saying {body}
example: what should i reply to {to}
example: suggest some replies for {to}

[card me.name]
says: Tell the user their own name
example: who am i
example: what's my name
example: do you know my name

[card me.number]
says: Tell the user their own phone number
example: what's my number
example: what is my phone number
example: tell me my number

[card me.email]
says: Tell the user their own email address
example: what's my email
example: what is my email address
example: tell me my email

[card me.relation]
says: Say who or where a person or place the user saved is
slot relation: text
example: who is my {relation}
example: who's my {relation}
example: tell me who my {relation} is

[card me.relation.save]
says: Remember who or where a person or place is to the user
slot value: text
slot relation: text
example: remember that {value} is my {relation}
example: remember my {relation} is {value}
example: my {relation} is {value}
