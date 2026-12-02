# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Runs Veya's regular expressions (written for `java.util.regex`) on Python's standard `re`.

Veya compiles its phrases with Kotlin's `Regex`, i.e. `java.util.regex.Pattern` with no flags. Java and
Python agree on most syntax; this module translates the parts that differ and refuses the parts it
cannot translate faithfully, so a phrase never silently means something else here:

- `(?<name>...)` becomes `(?P<name>...)`.
- `\\p{L}`, `\\p{N}` (Unicode letters and numbers) become explicit character ranges built from
  `unicodedata`; Python 3.12 and Java 21 both use Unicode 15.0. `\\p{Punct}` is Java's ASCII class.
- `.` excludes Java's line terminators (`\\n \\r \\u0085 \\u2028 \\u2029`), not only `\\n`.
- Patterns compile with `re.ASCII`: Java's `\\d \\s \\w \\b` are ASCII-only by default (`\\b` since
  JDK 19), exactly like Python's under `re.ASCII`.

Unsupported constructs (nested or intersected classes, `\\Q`, inline flags, back-references,
`\\h \\R \\z \\Z \\A \\G` and the like) raise `UnsupportedRegex`; none is used by Veya's lexicon.

These are the JVM's semantics, which Veya's unit tests run on. On a phone, Android's ICU regex treats
`\\b \\d \\s` and `\\p{Punct}` as Unicode-aware; that only matters for non-ASCII input.
"""

from __future__ import annotations

import functools
import re
import sys
import unicodedata

# Java's \p{Punct}: !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~
PUNCT_RANGES = r"!-/:-@\[-`{-~"
_DOT = "[^\\n\\r\\x85\\u2028\\u2029]"
_PASS_ESCAPES = set("dDsSwWbBntfr")


class UnsupportedRegex(ValueError):
    pass


def _char(code: int) -> str:
    return f"\\U{code:08x}" if code > 0xFFFF else f"\\u{code:04x}"


@functools.cache
def _category_ranges(prefix: str) -> str:
    """Character-class body for every code point whose general category starts with [prefix]."""
    out = []
    start = None
    for code in range(sys.maxunicode + 2):
        inside = code <= sys.maxunicode and unicodedata.category(chr(code)).startswith(prefix)
        if inside and start is None:
            start = code
        elif not inside and start is not None:
            end = code - 1
            out.append(_char(start) if start == end else f"{_char(start)}-{_char(end)}")
            start = None
    return "".join(out)


_PROPERTIES = {
    "L": lambda: _category_ranges("L"),
    "N": lambda: _category_ranges("N"),
    "Punct": lambda: PUNCT_RANGES,
}


def _property(pattern: str, index: int) -> tuple[str, int]:
    """The ranges of the `\\p{...}` starting at [index] (the `p`), and the index after it."""
    if index + 1 >= len(pattern) or pattern[index + 1] != "{":
        raise UnsupportedRegex(f"Only \\p{{Name}} is supported: {pattern!r}")
    end = pattern.find("}", index)
    name = pattern[index + 2 : end] if end > 0 else ""
    if name not in _PROPERTIES:
        raise UnsupportedRegex(f"Unsupported property \\p{{{name}}} in {pattern!r}")
    return _PROPERTIES[name](), end + 1


def translate(pattern: str) -> str:
    """[pattern] in Java syntax as an equivalent Python pattern (compile it with `re.ASCII`)."""
    out: list[str] = []
    index = 0
    in_class = False
    class_start = 0
    while index < len(pattern):
        char = pattern[index]
        if char == "\\":
            if index + 1 >= len(pattern):
                raise UnsupportedRegex(f"Trailing backslash in {pattern!r}")
            nxt = pattern[index + 1]
            if nxt in "pP":
                ranges, index = _property(pattern, index + 1)
                if in_class:
                    if nxt == "P":
                        raise UnsupportedRegex(f"\\P inside a class in {pattern!r}")
                    out.append(ranges)
                else:
                    out.append(("[^" if nxt == "P" else "[") + ranges + "]")
                continue
            if nxt.isalnum() and nxt not in _PASS_ESCAPES and nxt not in "xu":
                raise UnsupportedRegex(f"Unsupported escape \\{nxt} in {pattern!r}")
            out.append(pattern[index : index + 2])
            index += 2
            continue
        if in_class:
            if char == "[" or pattern.startswith("&&", index):
                raise UnsupportedRegex(f"Nested or intersected class in {pattern!r}")
            if char == "]":
                if index == class_start:
                    raise UnsupportedRegex(f"Class starting with ] in {pattern!r}")
                in_class = False
            out.append(char)
            index += 1
            continue
        if char == "[":
            in_class = True
            class_start = index + 1 + (pattern.startswith("^", index + 1))
            out.append(pattern[index : class_start])
            index = class_start
            continue
        if char == "(" and pattern.startswith("(?", index):
            rest = pattern[index + 2 : index + 4]
            if rest[:1] == "<" and rest[1:2].isalpha():
                out.append("(?P<")
                index += 3
                continue
            if rest[:1] in (":", "=", "!", ">") or rest in ("<=", "<!"):
                out.append(pattern[index : index + 2])
                index += 2
                continue
            raise UnsupportedRegex(f"Unsupported group (?{rest} in {pattern!r}")
        if char == ".":
            out.append(_DOT)
            index += 1
            continue
        if char == "{":
            quantifier = re.match(r"\{\d+(,\d*)?\}", pattern[index:])
            if not quantifier:
                raise UnsupportedRegex(f"Java rejects a bare {{ in {pattern!r}")
            out.append(quantifier.group())
            index += quantifier.end()
            continue
        out.append(char)
        index += 1
    if in_class:
        raise UnsupportedRegex(f"Unclosed class in {pattern!r}")
    return "".join(out)


@functools.lru_cache(maxsize=4096)
def compile(pattern: str) -> re.Pattern[str]:  # noqa: A001 - mirrors re.compile
    """Compiles a Java pattern with Java's default semantics."""
    return re.compile(translate(pattern), re.ASCII)


def escape(text: str) -> str:
    """A pattern matching [text] literally, like Kotlin's `Regex.escape`."""
    return re.escape(text)
