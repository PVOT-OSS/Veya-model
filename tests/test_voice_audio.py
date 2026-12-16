# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np

    from veya_model.voice import align, audio
except ImportError:  # numpy comes with the training requirements
    np = None


def tone(hz: float, seconds: float = 0.5, amplitude: float = 0.5):
    t = np.arange(int(audio.SAMPLE_RATE * seconds)) / audio.SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * hz * t)).astype(np.float32)


@unittest.skipIf(np is None, "needs numpy")
class AudioTest(unittest.TestCase):
    def test_every_feature_has_one_value_per_frame(self):
        f = audio.features(tone(220.0))
        frames = audio.frames_of(int(audio.SAMPLE_RATE * 0.5))
        self.assertEqual(f.mel.shape, (frames, audio.N_MELS))
        self.assertEqual(f.pitch.shape, (frames,))
        self.assertEqual(f.energy.shape, (frames,))

    def test_pitch_of_a_tone(self):
        for hz in (110.0, 220.0, 330.0):
            pitch = audio.yin(tone(hz))
            middle = pitch[5:-5]
            self.assertTrue(np.all(middle > 0), hz)
            self.assertLess(abs(float(np.median(middle)) - hz) / hz, 0.01, hz)

    def test_silence_is_unvoiced(self):
        self.assertTrue(np.all(audio.yin(np.zeros(audio.SAMPLE_RATE // 2, np.float32)) == 0))

    def test_louder_has_more_energy(self):
        quiet = audio.features(tone(220.0, amplitude=0.1)).energy.mean()
        loud = audio.features(tone(220.0, amplitude=0.5)).energy.mean()
        self.assertGreater(loud, 4 * quiet)

    def test_a_tone_lights_up_its_own_mel_band(self):
        mel = audio.features(tone(1000.0)).mel.mean(axis=0)
        centres = audio._mel_to_hz(
            np.linspace(audio._hz_to_mel(audio.F_MIN), audio._hz_to_mel(audio.F_MAX), audio.N_MELS + 2)
        )[1:-1]
        self.assertLess(abs(centres[int(np.argmax(mel))] - 1000.0), 60.0)

    def test_wav_round_trip(self):
        x = tone(440.0, 0.1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.wav"
            audio.write_wav(path, x)
            y, rate = audio.read_wav(path)
        self.assertEqual(rate, audio.SAMPLE_RATE)
        self.assertLess(float(np.max(np.abs(x - y))), 1e-3)


@unittest.skipIf(np is None, "needs numpy")
class AlignTest(unittest.TestCase):
    def test_finds_the_obvious_alignment(self):
        truth = [3, 1, 4, 2]
        frames = sum(truth)
        log_prob = np.full((len(truth), frames), -10.0)
        t = 0
        for c, d in enumerate(truth):
            log_prob[c, t : t + d] = 0.0
            t += d
        self.assertEqual(align.search(log_prob).tolist(), truth)

    def test_every_character_gets_a_frame_and_all_frames_are_used(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            chars = int(rng.integers(1, 12))
            frames = int(rng.integers(chars, 60))
            d = align.search(rng.normal(size=(chars, frames)))
            self.assertEqual(int(d.sum()), frames)
            self.assertTrue(np.all(d >= 1))

    def test_too_few_frames(self):
        with self.assertRaises(ValueError):
            align.search(np.zeros((5, 3)))


if __name__ == "__main__":
    unittest.main()
