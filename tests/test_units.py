# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""ConvertHandler declines a phrase match when Units.convert(source, target) is null.

Convertible pairs come from Veya's DeviceHandlersTest.convertsUnits and CapabilityCommandsTest; the
others are what the 0.9 phrase "{source} to/in {target}" also catches in ordinary commands.
"""

import unittest
from pathlib import Path

from veya_model.lexicon import load
from veya_model.units import Units, tokens

ROOT = Path(__file__).resolve().parent.parent


class UnitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.units = Units(load(ROOT / "data/lexicon/en.lex"))

    def test_converts_what_veyas_tests_convert(self):
        for source, target in [
            ("5 miles", "km"),  # "5 miles in km"
            ("212 f", "celsius"),  # "convert 212 f to celsius"
            ("a liter", "cups"),  # "how many cups in a liter"
            ("100 km/h", "mph"),  # "what's 100 km/h in mph"
            ("5km", "miles"),  # digits glued to the unit
            ("two hundred and five grams", "ounces"),
            ("twenty-one degrees celsius", "kelvin"),
            ("1.5 gb", "mb"),
            ("km", "miles"),  # no amount: one unit
        ]:
            self.assertTrue(self.units.convertible(source, target), f"{source} -> {target}")

    def test_declines_what_is_not_a_conversion(self):
        for source, target in [
            ("directions", "the station"),
            ("go", "settings"),
            ("listen", "some jazz"),
            ("5 miles", "celsius"),  # different kinds
            ("5", "km"),  # no unit
            ("5 miles", ""),
            ("open maps", "organic maps"),
            ("1.5e3 bytes", "kb"),  # "1.5e3" splits into "1.5" and "e3" before the amount is read
        ]:
            self.assertFalse(self.units.convertible(source, target), f"{source} -> {target}")

    def test_tokens_split_on_spaces_and_commas(self):
        self.assertEqual(["1", "000", "it's"], tokens(" 1,000  It’s "))


if __name__ == "__main__":
    unittest.main()
