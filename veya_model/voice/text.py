# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Writes a reply the way it is spoken: "Timer set for 10 min." becomes "timer set for ten minutes".

This is the reference for Veya's own front end: the Kotlin one must give the same words for every
case in golden/normalise.tsv. English only; what it doesn't understand it leaves as written.
"""
import re

ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
SCALES = [(10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand")]
ORDINAL_ENDINGS = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
    "nine": "ninth", "twelve": "twelfth",
}
MONTHS = (
    "january february march april may june july august september october november december"
).split()

# Unit spellings, singular and plural. Only units Veya's replies use.
UNITS = {
    "km": ("kilometre", "kilometres"), "m": ("metre", "metres"), "cm": ("centimetre", "centimetres"),
    "mm": ("millimetre", "millimetres"), "mi": ("mile", "miles"), "ft": ("foot", "feet"),
    "in": ("inch", "inches"), "yd": ("yard", "yards"), "kg": ("kilogram", "kilograms"),
    "g": ("gram", "grams"), "mg": ("milligram", "milligrams"), "lb": ("pound", "pounds"),
    "lbs": ("pound", "pounds"), "oz": ("ounce", "ounces"), "l": ("litre", "litres"),
    "ml": ("millilitre", "millilitres"), "km/h": ("kilometre per hour", "kilometres per hour"),
    "mph": ("mile per hour", "miles per hour"), "°c": ("degree celsius", "degrees celsius"),
    "°f": ("degree fahrenheit", "degrees fahrenheit"), "h": ("hour", "hours"),
    "hr": ("hour", "hours"), "hrs": ("hour", "hours"), "min": ("minute", "minutes"),
    "mins": ("minute", "minutes"), "s": ("second", "seconds"), "sec": ("second", "seconds"),
    "kb": ("kilobyte", "kilobytes"), "mb": ("megabyte", "megabytes"),
    "gb": ("gigabyte", "gigabytes"), "tb": ("terabyte", "terabytes"),
}
CURRENCIES = {"$": ("dollar", "dollars", "cent", "cents"), "₹": ("rupee", "rupees", "paisa", "paise"),
              "€": ("euro", "euros", "cent", "cents"), "£": ("pound", "pounds", "penny", "pence")}
ABBREVIATIONS = {"dr.": "doctor", "mr.": "mister", "mrs.": "missus", "ms.": "miz", "st.": "street",
                 "vs.": "versus", "etc.": "et cetera", "e.g.": "for example", "i.e.": "that is"}


def cardinal(n: int) -> str:
    if n < 0:
        return "minus " + cardinal(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return TENS[tens] + (" " + ONES[ones] if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return ONES[hundreds] + " hundred" + (" and " + cardinal(rest) if rest else "")
    for size, name in SCALES:
        if n >= size:
            high, rest = divmod(n, size)
            words = cardinal(high) + " " + name
            if rest:
                words += (" and " if rest < 100 else " ") + cardinal(rest)
            return words
    raise ValueError(n)


def ordinal(n: int) -> str:
    words = cardinal(n).split(" ")
    last = words[-1]
    if last in ORDINAL_ENDINGS:
        words[-1] = ORDINAL_ENDINGS[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


def year(n: int) -> str:
    """Years as people say them: 1999 is "nineteen ninety nine", 2026 "twenty twenty six"."""
    if 2000 <= n <= 2009:
        return cardinal(n)
    if 1000 <= n <= 2999 and n % 100 != 0:
        high, low = divmod(n, 100)
        return cardinal(high) + " " + ("oh " + cardinal(low) if low < 10 else cardinal(low))
    if 1000 <= n <= 2999:
        return cardinal(n // 100) + " hundred"
    return cardinal(n)


def decimal(text: str) -> str:
    whole, _, fraction = text.partition(".")
    words = cardinal(int(whole.replace(",", "") or "0"))
    if fraction:
        words += " point " + " ".join(ONES[int(d)] for d in fraction)
    return words


def _plural(value: str) -> bool:
    return value.replace(",", "") not in ("1", "1.0", "-1")


NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


def _time(m: re.Match) -> str:
    hour, minute, period = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower().replace(".", "")
    if minute == 0:
        words = cardinal(hour) + (" o'clock" if not period else "")
    elif minute < 10:
        words = cardinal(hour) + " oh " + cardinal(minute)
    else:
        words = cardinal(hour) + " " + cardinal(minute)
    if period:
        words += " " + " ".join(period)
    return words


def _date(m: re.Match) -> str:
    day, month, yr = int(m.group(1)), m.group(2).lower(), m.group(3)
    words = f"the {ordinal(day)} of {month}"
    return words + (" " + year(int(yr)) if yr else "")


def _date_month_first(m: re.Match) -> str:
    month, day, yr = m.group(1).lower(), int(m.group(2)), m.group(3)
    words = f"{month} {ordinal(day)}"
    return words + (" " + year(int(yr)) if yr else "")


def _money(m: re.Match) -> str:
    one, many, small_one, small_many = CURRENCIES[m.group(1)]
    whole, _, cents = m.group(2).replace(",", "").partition(".")
    words = cardinal(int(whole)) + " " + (one if whole == "1" else many)
    if cents and int(cents):
        c = int(cents.ljust(2, "0")[:2])
        words += " and " + cardinal(c) + " " + (small_one if c == 1 else small_many)
    return words


def _unit(m: re.Match) -> str:
    value, unit = m.group(1), m.group(2).lower()
    one, many = UNITS[unit]
    return decimal(value) + " " + (many if _plural(value) else one)


MONTH = "(" + "|".join(MONTHS) + ")"
UNIT = "(" + "|".join(sorted((re.escape(u) for u in UNITS), key=len, reverse=True)) + ")"

RULES = [
    (re.compile(r"\b(\d{1,2}):(\d{2})\s*(am|pm|a\.m\.|p\.m\.)?(?![\d:])", re.I), _time),
    (re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+" + MONTH + r"(?:,?\s+(\d{4}))?\b", re.I), _date),
    (re.compile(r"\b" + MONTH + r"\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b", re.I), _date_month_first),
    (re.compile(r"([$₹€£])\s?(\d[\d,]*(?:\.\d{1,2})?)"), _money),
    (re.compile(r"(" + NUMBER + r")\s?%"), lambda m: decimal(m.group(1)) + " percent"),
    (re.compile(r"(" + NUMBER + r")\s?" + UNIT + r"(?![a-z])", re.I), _unit),
    (re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.I), lambda m: ordinal(int(m.group(1)))),
    (re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b(?![.,]\d)"), lambda m: year(int(m.group(1)))),
    (re.compile(NUMBER), lambda m: decimal(m.group(0))),
]


def normalise(text: str) -> str:
    """Lowercase words and the punctuation that shapes speech (. , ? !), nothing else."""
    out = " " + text.strip() + " "
    for short, long in ABBREVIATIONS.items():
        # At the end of the text the abbreviation's full stop also ends the sentence.
        out = re.sub(r"(?<=\s)" + re.escape(short) + r"(?=\s*$)", long + ".", out, flags=re.I)
        out = re.sub(r"(?<=\s)" + re.escape(short) + r"(?=\s)", long, out, flags=re.I)
    for pattern, spoken in RULES:
        out = pattern.sub(spoken, out)
    out = out.replace("&", " and ").replace("+", " plus ").replace("=", " equals ")
    out = re.sub(r"[“”\"()\[\]{}*_#~|<>]", " ", out)
    out = re.sub(r"\s*([.,?!])\s*", r"\1 ", out)
    out = re.sub(r"[-–—/]", " ", out)
    out = re.sub(r"[^a-z0-9'.,?! ]", " ", out.lower())
    return re.sub(r"\s+", " ", out).strip()
