# SPDX-FileCopyrightText: 2026 Saalim Quadri <danascape@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Monotonic alignment search (Glow-TTS, Kim et al. 2020): the most likely way to hand every mel frame
to one character, in order, each character getting at least one frame."""
import numpy as np


def search(log_prob: np.ndarray) -> np.ndarray:
    """Durations, one per character, from log_prob of shape (characters, frames). Sums to frames.

    Needs at least as many frames as characters.
    """
    chars, frames = log_prob.shape
    if frames < chars:
        raise ValueError(f"{frames} frames can't cover {chars} characters")
    best = np.full((chars, frames), -np.inf)
    best[0, 0] = log_prob[0, 0]
    for t in range(1, frames):
        stay = best[:, t - 1]
        move = np.concatenate(([-np.inf], best[:-1, t - 1]))
        best[:, t] = np.maximum(stay, move) + log_prob[:, t]
    durations = np.zeros(chars, dtype=np.int64)
    c = chars - 1
    for t in range(frames - 1, -1, -1):
        durations[c] += 1
        if c > 0 and (t == c or best[c - 1, t - 1] > best[c, t - 1]):
            c -= 1
    return durations
