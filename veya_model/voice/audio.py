# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Audio features for the voice: waveforms, mel frames, pitch and energy, with numpy only.

One frame is HOP samples; mel, pitch and energy all come out with the same number of frames so the
acoustic model can predict them side by side.
"""
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 22050
N_FFT = 1024
HOP = 256
N_MELS = 80
F_MIN = 0.0
F_MAX = 8000.0
# Speech pitch lives here; anything outside is noise or an octave error.
PITCH_MIN = 60.0
PITCH_MAX = 500.0


@dataclass(frozen=True)
class Features:
    mel: np.ndarray  # (frames, N_MELS), natural log of magnitude
    pitch: np.ndarray  # (frames,), Hz, 0 where unvoiced
    energy: np.ndarray  # (frames,), L2 norm of the magnitude spectrum


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Mono float32 in [-1, 1] and its sample rate. 16-bit PCM only, which is what LJSpeech ships."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: only 16-bit PCM is read")
        frames = w.readframes(w.getnframes())
        rate = w.getframerate()
        channels = w.getnchannels()
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


def write_wav(path: Path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def frames_of(samples: int) -> int:
    return samples // HOP + 1


def stft_magnitude(audio: np.ndarray) -> np.ndarray:
    """(frames, N_FFT // 2 + 1). Centred, reflect-padded, Hann window."""
    padded = np.pad(audio, (N_FFT // 2, N_FFT // 2), mode="reflect")
    count = frames_of(len(audio))
    window = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(count)[:, None]
    return np.abs(np.fft.rfft(padded[idx] * window, axis=1)).astype(np.float32)


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filters(rate: int = SAMPLE_RATE) -> np.ndarray:
    """(N_MELS, N_FFT // 2 + 1) triangular filters, each normalised to unit area."""
    bins = np.linspace(0.0, rate / 2.0, N_FFT // 2 + 1)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(F_MIN), _hz_to_mel(F_MAX), N_MELS + 2))
    filters = np.zeros((N_MELS, len(bins)), dtype=np.float32)
    for m in range(N_MELS):
        low, centre, high = edges[m], edges[m + 1], edges[m + 2]
        rising = (bins - low) / (centre - low)
        falling = (high - bins) / (high - centre)
        filters[m] = np.maximum(0.0, np.minimum(rising, falling))
    filters *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return filters


_FILTERS = mel_filters()


def log_mel(magnitude: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(magnitude @ _FILTERS.T, 1e-5)).astype(np.float32)


def yin(audio: np.ndarray, rate: int = SAMPLE_RATE, threshold: float = 0.15) -> np.ndarray:
    """Pitch per frame in Hz (0 when unvoiced), by YIN (de Cheveigné and Kawahara, 2002).

    The window spans two periods of the lowest pitch, centred on each frame like the STFT.
    """
    tau_min = int(rate / PITCH_MAX)
    tau_max = int(rate / PITCH_MIN)
    width = 2 * tau_max
    padded = np.pad(audio, (width // 2, width // 2 + tau_max), mode="reflect")
    count = frames_of(len(audio))
    pitch = np.zeros(count, dtype=np.float32)
    for f in range(count):
        start = f * HOP
        x = padded[start : start + width + tau_max]
        if np.max(np.abs(x[:width])) < 1e-3:
            continue
        # Difference function for every lag at once, through cumulative sums of squares.
        frame = x[:width]
        energy = np.cumsum(np.concatenate(([0.0], x.astype(np.float64) ** 2)))
        lags = np.arange(1, tau_max + 1)
        cross = np.array([np.dot(frame, x[t : t + width]) for t in lags])
        d = (energy[width] - energy[0]) + (energy[lags + width] - energy[lags]) - 2.0 * cross
        cmnd = d * lags / np.maximum(np.cumsum(d), 1e-12)
        below = np.nonzero(cmnd[tau_min - 1 :] < threshold)[0]
        if len(below) == 0:
            continue
        t = below[0] + tau_min - 1
        # Walk to the bottom of this dip, then refine between lags with a parabola.
        while t + 1 < len(cmnd) and cmnd[t + 1] < cmnd[t]:
            t += 1
        if 0 < t < len(cmnd) - 1:
            a, b, c = cmnd[t - 1], cmnd[t], cmnd[t + 1]
            shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        else:
            shift = 0.0
        hz = rate / (lags[t] + shift)
        if PITCH_MIN <= hz <= PITCH_MAX:
            pitch[f] = hz
    return pitch


def features(audio: np.ndarray, rate: int = SAMPLE_RATE) -> Features:
    if rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz, got {rate}")
    magnitude = stft_magnitude(audio)
    return Features(
        mel=log_mel(magnitude),
        pitch=yin(audio, rate),
        energy=np.linalg.norm(magnitude, axis=1).astype(np.float32),
    )
