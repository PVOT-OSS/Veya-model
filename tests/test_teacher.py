# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import re
import unittest
from pathlib import Path

from veya_model.teacher import ALLOWED, IntegrityError, manifest, pin

ROOT = Path(__file__).resolve().parent.parent


class TeacherTest(unittest.TestCase):
    def test_every_teacher_is_allowed_and_pinned(self):
        policy = (ROOT / "docs/data-policy.md").read_text(encoding="utf-8")
        for name, entry in manifest().items():
            self.assertEqual(ALLOWED.get(name), entry["licence"], name)
            self.assertIn(name, policy)
            self.assertRegex(entry["revision"], r"^[0-9a-f]{40}$")
            self.assertTrue(entry["files"])
            for digest in entry["files"].values():
                self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", digest))

    def test_a_teacher_off_the_allow_list_is_refused(self):
        path = ROOT / "data/teachers.toml"
        with self.assertRaises(KeyError):
            pin("some-chat-model", path)
        self.assertEqual("MIT", pin("multilingual-e5-small", path)["licence"])
        self.assertTrue(issubclass(IntegrityError, RuntimeError))


if __name__ == "__main__":
    unittest.main()
