# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from veya_model.build import build, main, write
from veya_model.dataset import DEFAULT_HELD_OUT, SPLITS, TEST_UNSEEN

ROOT = Path(__file__).resolve().parent.parent
SMALL = ["--no-external", "--per-phrase", "3", "--seed", "4"]


class BuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "generated"
        cls.card = Path(cls.tmp.name) / "data-card.md"
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            cls.status = main([*SMALL, "--out", str(cls.out), "--card", str(cls.card)])
        cls.printed = printed.getvalue()
        cls.splits = {
            s: [json.loads(line) for line in (cls.out / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
            for s in SPLITS
        }

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def negatives(self, split):
        lines = (self.out / f"negatives_{split}.jsonl").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def test_writes_every_file_with_its_checksum(self):
        self.assertEqual(0, self.status)
        sums = dict(
            reversed(line.split("  ")) for line in (self.out / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        )
        self.assertEqual(
            {"cards.json", "report.json", "data-card.md"}
            | {f"{s}.jsonl" for s in SPLITS}
            | {f"negatives_{s}.jsonl" for s in SPLITS}
            | {f"ambiguous_{s}.jsonl" for s in ("train", "validation", "test")},
            set(sums),
        )
        for name, digest in sums.items():
            self.assertEqual(digest, hashlib.sha256((self.out / name).read_bytes()).hexdigest(), name)
        self.assertEqual((self.out / "data-card.md").read_text(), self.card.read_text())

    def test_held_out_actions_never_reach_training(self):
        for split in ("train", "validation", "test"):
            self.assertFalse({r["action"] for r in self.splits[split]} & set(DEFAULT_HELD_OUT), split)
            for negative in self.negatives(split):
                self.assertNotIn(negative["action"], DEFAULT_HELD_OUT)
                self.assertNotIn(negative["negative"], DEFAULT_HELD_OUT)
        self.assertEqual(set(DEFAULT_HELD_OUT), {r["action"] for r in self.splits[TEST_UNSEEN]})
        cards = json.loads((self.out / "cards.json").read_text(encoding="utf-8"))
        self.assertEqual(set(DEFAULT_HELD_OUT), {c["action"] for c in cards if c["held_out"]})

    def test_no_text_is_in_two_splits(self):
        seen = {}
        for split, rows in self.splits.items():
            for row in rows:
                self.assertNotIn(row["text"], seen, f"{split} and {seen.get(row['text'])}")
                seen[row["text"]] = split

    def test_the_report_and_card_show_contamination(self):
        report = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        for split in ("validation", "test", "test_unseen"):
            self.assertEqual(0, report["contamination"][f"{split}/all"]["exact"], split)
        card = self.card.read_text(encoding="utf-8")
        self.assertTrue(card.startswith("<!--\nSPDX-FileCopyrightText"))
        for heading in ("## Sources", "## Splits", "## Rows per action", "## Hard negatives", "## Contamination"):
            self.assertIn(heading, card)
        self.assertIn("`command.video` (held out)", card)
        self.assertIn("overlap@4", self.printed)

    def test_the_same_seed_gives_the_same_bytes_whatever_the_hash_seed(self):
        sums = []
        with tempfile.TemporaryDirectory() as tmp:
            for hash_seed in ("1", "2"):
                out = Path(tmp) / hash_seed
                env = {**os.environ, "PYTHONHASHSEED": hash_seed}
                subprocess.run(
                    [sys.executable, "-m", "veya_model.build", *SMALL, "--out", str(out)],
                    cwd=ROOT,
                    env=env,
                    check=True,
                    capture_output=True,
                )
                sums.append((out / "SHA256SUMS").read_text())
        self.assertEqual(sums[0], sums[1])
        self.assertEqual(sums[0], (self.out / "SHA256SUMS").read_text())

    def test_unknown_held_out_actions_are_refused(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(1, main([*SMALL, "--held-out", "command.teleport", "--out", self.tmp.name]))
        self.assertIn("command.teleport", err.getvalue())

    def test_build_and_write_are_usable_from_python(self):
        b = build(seed=4, per_phrase=2, sources=())
        with tempfile.TemporaryDirectory() as tmp:
            sums = write(b, Path(tmp))
        self.assertIn("train.jsonl", sums)


if __name__ == "__main__":
    unittest.main()
