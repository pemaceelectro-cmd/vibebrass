"""Measurements on a held note."""
from __future__ import annotations

import numpy as np


def cents(measured, target):
    return 1200 * np.log2(measured / target)


def pitch(x, fs, expected):
    """(Hz, periodicity from 0 to 1): the shortest period that explains the sound, sought from a fifth of `expected` to 2.2 times it."""
    x = x - x.mean()
    n = len(x)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    r = np.fft.irfft(np.abs(np.fft.rfft(x, size)) ** 2)[:n]
    energy = np.r_[0.0, np.cumsum(x * x)]
    low, high = int(fs / (2.2 * expected)), min(int(5 * fs / expected), n // 2)
    lag = np.arange(low, high)
    score = r[low:high] / np.sqrt(np.maximum(energy[n - lag] * (energy[n] - energy[lag]), 1e-300))
    top = np.flatnonzero((score[1:-1] > score[:-2]) & (score[1:-1] >= score[2:])) + 1
    if not len(top):
        return 0.0, 0.0
    k = top[np.argmax(score[top] > score[top].max() - 0.05)]
    # Then over many periods, for the precision.
    period = _vertex(score, k) + low
    many = max(1, int(0.5 * n / period))
    for m in (many // 8, many // 2, many):
        if m > 1:
            at = int(round(m * period)) - 3
            near = r[at:at + 7]
            if len(near) == 7 and 0 < (j := int(np.argmax(near))) < 6:
                period = (at + _vertex(near, j)) / m
    return fs / period, float(score[k])


def _vertex(y, k):
    a, b, c = y[k - 1], y[k], y[k + 1]
    return k + 0.5 * (a - c) / (a - 2 * b + c)


def level_db(x):
    """Sound pressure level of a pressure in Pa."""
    return 20 * np.log10(np.sqrt(np.mean(np.square(x))) / 2e-5 + 1e-12)


def centroid(x, fs):
    """Hz, centre of the power spectrum."""
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    return float(power @ np.fft.rfftfreq(len(x), 1 / fs) / max(power.sum(), 1e-300))


def rise_time(x, fs, held=0.2):
    """s until the envelope first reaches 70 % of its value at the end."""
    n = int(0.01 * fs)
    envelope = np.sqrt(np.convolve(x * x, np.ones(n) / n, "same"))
    return float(np.argmax(envelope > 0.7 * envelope[-int(held * fs):-n].mean()) / fs)
