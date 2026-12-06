# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import json
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class PhoneChecksTest(unittest.TestCase):
    def test_every_check_names_a_card_it_is_given(self):
        checks = tomllib.loads((ROOT / "data/checks/phone.toml").read_text(encoding="utf-8"))["check"]
        generated = ROOT / "data/generated/cards.json"
        if not generated.exists():
            self.skipTest("run python3 -m veya_model.build first")
        actions = {c["action"] for c in json.loads(generated.read_text(encoding="utf-8"))}
        for check in checks:
            given = actions | ({check["card"]["action"]} if "card" in check else set())
            self.assertIn(check["action"], given, check["text"])
            for name in check.get("slots", {}):
                self.assertIsInstance(check["slots"][name], str)


if __name__ == "__main__":
    unittest.main()
