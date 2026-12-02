# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USES = {"train", "eval", "excluded"}


class SourcesTest(unittest.TestCase):
    def setUp(self):
        self.sources = tomllib.loads((ROOT / "data/sources.toml").read_text(encoding="utf-8"))

    def test_every_source_has_a_licence_link_and_use(self):
        for name, source in self.sources.items():
            self.assertIn(source.get("use"), USES, name)
            self.assertTrue(source.get("licence"), name)
            self.assertTrue(source.get("url", "").startswith("https://"), name)

    def test_restrictive_licences_never_train(self):
        for name, source in self.sources.items():
            licence = source["licence"]
            if "-NC" in licence or "-ND" in licence or "non-commercial" in licence or "unclear" in licence:
                self.assertEqual("excluded", source["use"], name)
            if "-SA" in licence:
                self.assertNotEqual("train", source["use"], f"{name}: share-alike is eval only for now")


if __name__ == "__main__":
    unittest.main()
