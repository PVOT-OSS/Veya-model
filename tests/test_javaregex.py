# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import unittest

from veya_model.javaregex import UnsupportedRegex, compile, translate


class JavaRegexTest(unittest.TestCase):
    """Java semantics (JDK 21, no flags) checked against `java.util.regex` by hand."""

    def test_named_groups(self):
        found = compile(r"open (?<app>.+?)( app)?").fullmatch("open maps app")
        self.assertEqual("maps", found.group("app"))
        self.assertIn("(?<=a)", translate("(?<=a)b"))

    def test_unicode_letters_and_numbers(self):
        letters = compile(r"[\p{L}\p{N} ]+")
        self.assertTrue(letters.fullmatch("café жар 42 ²"))
        self.assertIsNone(letters.fullmatch("a-b"))
        self.assertTrue(compile(r"\p{L}{2,}").fullmatch("日本"))
        self.assertTrue(compile(r"\P{L}").fullmatch("1"))

    def test_ascii_shorthands_like_java(self):
        self.assertIsNone(compile(r"\d").fullmatch("٣"))  # Java's \d is ASCII
        self.assertIsNone(compile(r"\s").fullmatch(" "))
        self.assertTrue(compile(r"é\b").search("éa"))  # é is not a word character for \b

    def test_punct_is_java_ascii_punctuation(self):
        punct = compile(r"\p{Punct}")
        for char in "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~":
            self.assertTrue(punct.fullmatch(char), char)
        for char in "€¿×":
            self.assertIsNone(punct.fullmatch(char), char)

    def test_dot_excludes_java_line_terminators(self):
        dot = compile(".")
        for char in "\n\r\u0085\u2028\u2029":
            self.assertIsNone(dot.fullmatch(char), repr(char))
        self.assertTrue(compile("a.c").fullmatch("a\tc"))

    def test_lazy_and_possessive_quantifiers_pass_through(self):
        found = compile(r"(?<a>.+?)(?<b>\d*)").fullmatch("ab12")
        self.assertEqual(("ab", "12"), (found.group("a"), found.group("b")))  # as in Java
        self.assertTrue(compile(r"a{2,}").fullmatch("aaa"))

    def test_refuses_what_it_cannot_mirror(self):
        for pattern in [r"\Qa\E", "(?i)a", "[a[b]]", "[a&&b]", r"\h", r"\Z", "a{", r"(a)\1", r"\p{Lu}"]:
            with self.assertRaises(UnsupportedRegex, msg=pattern):
                translate(pattern)


if __name__ == "__main__":
    unittest.main()
