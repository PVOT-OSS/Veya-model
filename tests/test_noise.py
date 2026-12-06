# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import random
import unittest

from veya_model.noise import Noise, short_forms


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

    def test_a_request_without_room_for_noise_stays(self):
        self.assertEqual("hi", Noise({})("hi", random.Random(1)))


if __name__ == "__main__":
    unittest.main()
