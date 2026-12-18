# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import contextlib
import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from veya_model import external
from veya_model.dataset import NONE, TEST, TRAIN, VALIDATION
from veya_model.expand import expander
from veya_model.external import (
    AGREED,
    DROP_ANSWERED,
    DROP_DISAGREE,
    DROP_RULE,
    DROP_UNRESOLVED,
    EXTERNAL,
    OUT_OF_SCOPE,
    RESOLVED,
    TRUSTED,
    UNMAPPED,
    Example,
    IntegrityError,
    Pin,
    SourceNotAllowed,
    apply,
    mapping,
    outcomes,
    pin,
    require,
    sources,
)


def archive(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class ManifestTest(unittest.TestCase):
    def test_only_train_sources_load(self):
        manifest = sources()
        for name in EXTERNAL:
            self.assertEqual("train", require(name, manifest)["use"])
            p = pin(name, manifest)
            self.assertTrue(p.download.startswith("https://"))
            self.assertTrue(all(len(h) == 64 for h in p.files.values()), name)
        for name in ("schema-guided-dialogue", "samsum", "phonebench", "not-listed"):
            with self.assertRaises(SourceNotAllowed):
                pin(name, manifest)

    def test_pins_name_a_fixed_revision(self):
        manifest = sources()
        self.assertEqual("1.1", pin("massive", manifest).revision)
        for name in ("clinc150", "snips"):
            p = pin(name, manifest)
            self.assertRegex(p.revision, r"^[0-9a-f]{40}$")
            self.assertIn(p.revision, p.download)
            self.assertTrue(all(f.startswith(f"{p.download.split('/')[4]}-{p.revision}/") for f in p.files))


class FetchTest(unittest.TestCase):
    def setUp(self):
        self.files = {"top/data/a.json": b'{"x": 1}'}
        self.blob = archive(self.files)
        self.pin = Pin("demo", "CC0-1.0", "1", "https://example.org/demo.tar.gz", sha(self.blob),
                       {k: sha(v) for k, v in self.files.items()})
        self.calls = 0

    def opener(self, blob):
        def open_url(url):
            self.calls += 1
            self.assertEqual(self.pin.download, url)
            return Response(blob)
        return open_url

    def test_fetch_checks_and_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            path = external.fetch(self.pin, cache, self.opener(self.blob))
            self.assertEqual(self.blob, path.read_bytes())
            external.fetch(self.pin, cache, self.opener(self.blob))
            self.assertEqual(1, self.calls)  # the checked copy is reused
            self.assertEqual(self.files, external.read(self.pin, cache))

    def test_a_changed_file_is_refused_and_not_kept(self):
        tampered = archive({"top/data/a.json": b'{"x": 2}'})
        loose = Pin(self.pin.name, self.pin.licence, "1", self.pin.download, None, self.pin.files)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(IntegrityError):
                external.fetch(loose, Path(tmp), self.opener(tampered))
            self.assertEqual([], list(Path(tmp).iterdir()))

    def test_a_changed_archive_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(IntegrityError):
                external.fetch(self.pin, Path(tmp), self.opener(archive({**self.files, "top/extra": b""})))

    def test_reading_without_a_download_says_how_to_get_it(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(FileNotFoundError, "fetch"):
            external.read(self.pin, Path(tmp))

    def test_the_command_line_reports_a_missing_cache(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(1, external.main(["check", "--cache", tmp, "snips"]))
        self.assertIn("snips", err.getvalue())


class LoaderTest(unittest.TestCase):
    def test_massive(self):
        lines = [
            {"utt": "wake me up at five am", "intent": "alarm_set", "partition": "train"},
            {"utt": "what's the weather", "intent": "weather_query", "partition": "dev"},
            {"utt": "olly hi", "intent": "general_greet", "partition": "test"},
        ]
        data = "\n".join(json.dumps(x) for x in lines).encode()
        got = list(external.massive({"1.1/data/en-US.jsonl": data}))
        self.assertEqual([TRAIN, VALIDATION, TEST], [e.split for e in got])
        self.assertEqual(Example("wake me up at five am", "alarm_set", TRAIN), got[0])

    def test_clinc150(self):
        table = {"train": [["set a timer", "timer"]], "oos_train": [["how tall is a giraffe", "oos"]],
                 "val": [], "oos_val": [], "test": [["what time is it", "time"]], "oos_test": []}
        got = list(external.clinc150({"x/data/data_full.json": json.dumps(table).encode()}))
        self.assertEqual([("timer", TRAIN), ("oos", TRAIN), ("time", TEST)], [(e.label, e.split) for e in got])

    def test_snips_joins_parts_and_reads_latin1(self):
        query = {"data": [{"text": "play "}, {"text": "Beyoncé", "entity": "artist"}]}
        train = range(200)
        files = {
            "r/PlayMusic/train_PlayMusic_full.json": json.dumps(
                {"PlayMusic": [query] + [{"data": [{"text": f"play song {i}"}]} for i in train]}, ensure_ascii=False
            ).encode("latin-1"),
            "r/PlayMusic/validate_PlayMusic.json": json.dumps({"PlayMusic": [query]}).encode(),
        }
        got = list(external.snips(files, seed=1))
        self.assertEqual("play Beyoncé", got[0].text)
        self.assertEqual(TEST, got[-1].split)
        self.assertEqual({TRAIN, VALIDATION}, {e.split for e in got[:-1]})
        self.assertEqual([e.split for e in got], [e.split for e in external.snips(files, seed=1)])


class MappingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = expander().matcher

    def test_mappings_cover_every_released_label_and_name_known_actions(self):
        sizes = {"massive": 60, "clinc150": 151, "snips": 7}
        for name in EXTERNAL:
            table = mapping(name, self.matcher.intents)
            self.assertEqual(sizes[name], len(table), name)

    def test_unknown_actions_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "x.toml").write_text('[labels]\na = "command.teleport"\n')
            with self.assertRaises(ValueError):
                mapping("x", self.matcher.intents, Path(tmp))
            Path(tmp, "y.toml").write_text('[labels]\na = ["none", "time.now"]\n')
            with self.assertRaises(ValueError):
                mapping("y", self.matcher.intents, Path(tmp))

    def test_a_split_sends_the_rows_its_regex_finds_to_another_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "s.toml").write_text(
                '[labels]\nhi = "talk.greeting"\n[split.hi]\n"talk.wellbeing" = \'\\bhow\\b\'\n'
            )
            table = mapping("s", self.matcher.intents, Path(tmp))
            examples = [Example("hello there", "hi", TRAIN), Example("hey, how are you doing today", "hi", TRAIN),
                        Example("howdy", "hi", TRAIN)]
            rows, _ = apply("s", iter(examples), table, self.matcher)
            self.assertEqual(["talk.greeting", "talk.wellbeing", "talk.greeting"], [r.action for r in rows])
            Path(tmp, "t.toml").write_text('[labels]\nhi = "none"\n[split.hi]\n"talk.wellbeing" = "how"\n')
            out_of_scope = [Example("price of a train ticket", "hi", TRAIN), examples[1]]
            rows, _ = apply("t", iter(out_of_scope), mapping("t", self.matcher.intents, Path(tmp)), self.matcher)
            self.assertEqual(["none", "talk.wellbeing"], [r.action for r in rows])
            for bad in ('hi = ["talk.greeting", "talk.wellbeing"]\n[split.hi]\n"talk.wellbeing" = "how"\n',
                        'hi = "talk.greeting"\n[split.hi]\n"none" = "how"\n'):
                Path(tmp, "u.toml").write_text("[labels]\n" + bad)
                with self.assertRaises(ValueError):
                    mapping("u", self.matcher.intents, Path(tmp))

    def test_a_drop_rule_drops_the_rows_its_regex_finds(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "d.toml").write_text(
                '[labels]\nrename = "me.relation.save"\n[drop]\nrename = \'\\bdifferent name\\b\'\n'
            )
            table = mapping("d", self.matcher.intents, Path(tmp))
            examples = [Example("you can call me sarah", "rename", TRAIN),
                        Example("call me a different name", "rename", TRAIN)]
            rows, report = apply("d", iter(examples), table, self.matcher)
            self.assertEqual(["you can call me sarah"], [r.text for r in rows])
            self.assertEqual(1, outcomes(report)[DROP_RULE])
            Path(tmp, "n.toml").write_text('[labels]\nrename = "none"\n[drop]\nrename = "x"\n')
            with self.assertRaises(ValueError):
                mapping("n", self.matcher.intents, Path(tmp))

    def test_clinc150_saves_a_name_only_from_rows_that_say_one(self):
        table = mapping("clinc150", self.matcher.intents)
        examples = [Example(t, "change_user_name", TRAIN) for t in
                    ("you can call me sarah", "change my name to bob", "change my name", "call me something else",
                     "i want you to call me this new name", "how do i change the name you use to address me")]
        rows, _ = apply("clinc150", iter(examples), table, self.matcher)
        self.assertEqual(["you can call me sarah", "change my name to bob"], [r.text for r in rows])
        self.assertEqual({"me.relation.save"}, {r.action for r in rows})

    def test_outcomes(self):
        table = {
            "timer": "command.timer",
            "call": ("command.call", "command.call.contact"),
            "weather": NONE,
            "time": "time.now",
        }
        examples = [
            Example("Set a timer for 10 minutes", "timer", TRAIN),  # the rules agree
            Example("I need a countdown of ten minutes", "timer", TRAIN),  # the rules miss it: trusted
            Example("call mom", "call", TRAIN),  # resolved to the contact caller
            Example("ring the bell please", "call", TRAIN),  # contact caller, listed: kept
            Example("can you get me directions home", "call", TRAIN),  # not listed: dropped
            Example("what's the weather like", "weather", TEST),  # out of scope: none
            Example("play some jazz", "weather", TEST),  # out of scope, but Veya plays it: dropped
            Example("set a timer for 5 minutes", "time", TEST),  # the rules say timer: dropped
            Example("what is the meaning of life", "life", TEST),  # unmapped: none
        ]
        rows, report = apply("demo", iter(examples), table, self.matcher)
        self.assertEqual(
            [
                ("set a timer for 10 minutes", "command.timer"),
                ("i need a countdown of ten minutes", "command.timer"),
                ("call mom", "command.call.contact"),
                ("ring the bell", "command.call.contact"),
                ("what's the weather like", NONE),
                ("what is the meaning of life", NONE),
            ],
            [(r.text, r.action) for r in rows],
        )
        self.assertEqual("demo:timer", rows[0].origin)
        self.assertIsNone(rows[0].slots)
        self.assertEqual([TRAIN, TRAIN, TRAIN, TRAIN, TEST, TEST], [r.split for r in rows])
        by_label = outcomes(report, (0, 1))
        self.assertEqual(1, by_label[("timer", AGREED)])
        self.assertEqual(1, by_label[("timer", TRUSTED)])
        self.assertEqual(2, by_label[("call", RESOLVED)])
        self.assertEqual(1, by_label[("call", DROP_UNRESOLVED)])
        self.assertEqual(1, by_label[("weather", DROP_ANSWERED)])
        self.assertEqual(1, by_label[("time", DROP_DISAGREE)])
        self.assertEqual(1, by_label[(f"life {UNMAPPED}", OUT_OF_SCOPE)])
        self.assertEqual(1, report[("weather", DROP_ANSWERED, "command.play")])
        self.assertEqual(len(examples), sum(outcomes(report).values()))


if __name__ == "__main__":
    unittest.main()
