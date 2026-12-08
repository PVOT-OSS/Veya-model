# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import random
import unittest

from veya_model.noise import Noise, fillers, short_forms


class NoiseTest(unittest.TestCase):
    def test_short_forms_are_read(self):
        short = short_forms()
        self.assertIn("pls", short["please"])
        self.assertIn("lvl", short["level"])

    def test_noise_changes_a_request_a_little(self):
        noise = Noise()
        text = "what is my battery level please"
        for k in range(50):
            noisy = noise(text, random.Random(k))
            self.assertNotEqual(text, noisy)
            self.assertLessEqual(abs(len(noisy) - len(text)), 12)
            self.assertEqual(len(text.split()), len(noisy.split()))

    def test_the_same_seed_gives_the_same_noise(self):
        noise = Noise()
        self.assertEqual(noise("send a message to mom", random.Random(3)), noise("send a message to mom", random.Random(3)))

    def test_fillers_are_off_unless_asked_for(self):
        self.assertIn("pls", fillers())
        for k in range(30):
            self.assertFalse({"pls", "plz", "ok"} & set(Noise()("set a timer for ten minutes", random.Random(k)).split()))

    def test_a_filler_goes_in_at_most_once(self):
        noise = Noise({}, ["pls"])
        outs = {noise("timer 10 min", random.Random(k)) for k in range(30)}
        self.assertTrue({"pls timer 10 min", "timer 10 min pls"} & outs)
        self.assertTrue(all(o.split().count("pls") <= 1 for o in outs))

    def test_a_request_without_room_for_noise_stays(self):
        self.assertEqual("hi", Noise({})("hi", random.Random(1)))


if __name__ == "__main__":
    unittest.main()
