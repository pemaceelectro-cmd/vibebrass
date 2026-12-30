"""Puts players in a room: what their bells send forward is heard directly, what they send all around feeds the reflections."""
from __future__ import annotations

import numpy as np
from scipy.signal import fftconvolve

from ..acoustics.room_reverb import RoomReverb
from ..model.bore import C
from ..wav import RATE

LARGEST_INDEX = 10.0                    # of the directivity, as a ratio of powers
TAPS = 255
HEIGHT = 1.45                           # m, of a bell


def all_around(x, bell_radius):
    """The mean pressure around a bell (in power), from that on its axis: the high notes of a sound go forward only. Rate of the files."""
    f = np.fft.rfftfreq(TAPS + 1, 1 / RATE)
    index = np.minimum(1 + (2 * np.pi * f / C * bell_radius) ** 2, LARGEST_INDEX)
    h = np.roll(np.fft.irfft(index ** -0.5), TAPS // 2)[:TAPS] * np.hanning(TAPS + 2)[1:-1]
    return fftconvolve(x, h, "full")[TAPS // 2:][:len(x)]


def in_room(room, setup, conductor, players, tail=2.0):
    """Stereo sound at RATE. players: [(pressure at 1 m at RATE, bell radius, (x, y) from the conductor in m: to the right, to the hall)].

    The bells are taken as pointing at the microphones."""
    if not players:
        raise ValueError("at least one player is needed")
    size = max(len(x) for x, _, _ in players)
    ahead = np.array([np.pad(x, (0, size - len(x))) for x, _, _ in players])
    around = np.array([np.pad(all_around(x, r), (0, size - len(x))) for x, r, _ in players])
    positions = [(conductor[0] + at[0], conductor[1] + at[1], HEIGHT) for _, _, at in players]
    microphones = setup.microphones(conductor)
    direct = RoomReverb(room, positions, microphones, RATE, (1.0, 0.0, 0.0)).render(ahead, tail)
    return direct + RoomReverb(room, positions, microphones, RATE, (0.0, 1.0, 1.0)).render(around, tail)
