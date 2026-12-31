"""48 kHz, 24-bit WAV files."""
from __future__ import annotations

import wave

import numpy as np
from scipy.signal import resample_poly

from .dsp.air_column import FS

RATE = 48000
PEAK = 10 ** (-1 / 20)                  # of full scale


def to_file_rate(x):
    """From the rate of the engine to that of the file."""
    return resample_poly(x, RATE, FS, axis=-1)


def samples(x, gain):
    """The bytes of a 24-bit file. x: [channel, frame]."""
    whole = np.round(np.clip(np.asarray(x, float) * gain, -1, 1) * (2 ** 23 - 1)).astype("<i4").T
    return np.ascontiguousarray(whole).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()


def write(path, x, gain=None):
    """x: [frame] or [channel, frame]. gain: from the unit of x to full scale; when None, the loudest sample is put at -1 dB."""
    x = np.atleast_2d(np.asarray(x, float))
    if not np.all(np.isfinite(x)):
        raise ValueError("the sound is not finite")
    if gain is None:
        gain = PEAK / max(np.abs(x).max(), 1e-30)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(x.shape[0])
        file.setsampwidth(3)
        file.setframerate(RATE)
        file.writeframes(samples(x, gain))
    return gain
