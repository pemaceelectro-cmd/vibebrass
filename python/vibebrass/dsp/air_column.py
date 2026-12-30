"""What the audio loop needs of an air column: delays, scattering, and the filters of the bell."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..model import bore as acoustics
from . import brass_kernel as kernel

FS = 96000
SIZE = 1 << 14                          # of the transforms
SHIFT = 16                              # samples: the filters start before zero, the tube gives this time back
BELL_TAPS, HORN_TAPS = 768, 256         # of a bell of SHORT_BELL
LONG_BELL_TAPS, LONG_HORN_TAPS = 1536, 1024     # of a longer one: its low notes also ring for longer
WIDE_BELL_TAPS, WIDE_HORN_TAPS = 4096, 2048     # of a tuba, whose bell is most of the tube
SHORT_BELL, LONG_BELL = 0.6, 1.8        # m
HEAD = 150                              # samples: the travel in a bell beyond this is left out of what is heard, which comes that much sooner
FADE_OUT = (28000.0, 44000.0)           # Hz: nothing is asked of the filters above
STEEP = 1.2                             # (gamma + 1) / 2 of air


def _impulse(response, f, taps, sooner=0):
    """Finite impulse response, delayed by SHIFT - sooner, with a soft end."""
    low, high = FADE_OUT
    x = np.clip((f - low) / (high - low), 0, 1)
    r = response * np.cos(np.pi / 2 * x) ** 2 * np.exp(-2j * np.pi * f * (SHIFT - sooner) / FS)
    r[0] = r[1].real
    r[-1] = 0
    h = np.fft.irfft(r, SIZE)[:taps]
    tail = taps // 8
    h[-tail:] *= np.cos(np.pi / 2 * np.arange(tail) / tail) ** 2
    return h


@dataclass(frozen=True)
class AirColumn:
    constants: np.ndarray               # as in the kernel, lip width and steepening left to the player
    scatter: np.ndarray                 # [cell]
    bells: np.ndarray                   # [valves, tap]
    horn: np.ndarray                    # [state of the bell, tap]: one state, or two if a hand can stop it
    states: np.ndarray                  # [valves], state of the bell
    delays: np.ndarray                  # [valves], samples, homeward
    length: float                       # m: way of the sound where it gets steeper

    def constants_for(self, lip_width, brassiness):
        c = self.constants.copy()
        c[kernel.LIP_WIDTH] = lip_width
        c[kernel.STEEPENING] = STEEP * brassiness * self.length / (acoustics.RHO * acoustics.C ** 3) * FS / kernel.SEGMENTS
        return c


def design(bore, extras, hand=None, stopped=None):
    """extras: length that each combination of valves adds to the tube, m. stopped: for each, whether the hand closes the bell."""
    states = np.zeros(len(extras), np.int64) if stopped is None else np.asarray(stopped, np.int64)
    f = np.fft.rfftfreq(SIZE, 1 / FS)
    f[0] = 1e-3
    step = acoustics.C / FS
    radii = bore.mouthpipe(step)
    area = np.pi * np.r_[radii, bore.tube_radius] ** 2
    whole = len(radii) * step - bore.backbore_length - bore.leadpipe_length       # what rounding took from the tube
    outward = bore.tube_length - whole
    waves = [acoustics.bell_waves(bore, f, hand, bool(k)) for k in range(states.max() + 1)]
    # The losses of the mouthpipe are given to the tube.
    narrow = np.sum(step / radii)
    root = acoustics.LOSS * np.sqrt(f) * (1 + 1j)
    bells, delays = [], []
    bell_taps, horn_taps = (BELL_TAPS, HORN_TAPS) if bore.bell_length <= SHORT_BELL else (LONG_BELL_TAPS, LONG_HORN_TAPS) if bore.bell_length <= LONG_BELL \
        else (WIDE_BELL_TAPS, WIDE_HORN_TAPS)
    for extra, state in zip(extras, states):
        way = 2 * ((bore.tube_length + extra) / bore.tube_radius + narrow)
        bells.append(_impulse(waves[state][0] * np.exp(-root * way), f, bell_taps))
        segment = outward / step / kernel.SEGMENTS
        delays.append((2 * (outward + extra)) / step - kernel.SEGMENTS * segment - SHIFT)
    # In the bell the wave spreads, and soon stops getting steeper. The valves are left out.
    length = bore.tube_length + bore.leadpipe_length + 0.25 * bore.bell_length
    horn = np.array([_impulse(transmittance * np.exp(-root * (bore.tube_length / bore.tube_radius + narrow)), f,
                              horn_taps, max(0, int(bore.bell_length / step) - HEAD)) for _, transmittance in waves])
    if bore.bell_length > LONG_BELL:    # a steady flow is not heard: what the end of the response cut would let it through
        window = np.hanning(horn_taps + 2)[1:-1]
        horn -= horn.sum(axis=1, keepdims=True) * window / window.sum()
    c = np.zeros(kernel.CONSTANTS)
    c[kernel.COMPLIANCE], c[kernel.INERTANCE] = bore.compliance, bore.inertance
    c[kernel.FIRST_IMPEDANCE] = acoustics.RHO * acoustics.C / area[0]
    c[kernel.SEGMENT_DELAY] = outward / step / kernel.SEGMENTS
    c[kernel.DENSITY], c[kernel.THROAT_AREA] = acoustics.RHO, np.pi * bore.throat_radius ** 2
    return AirColumn(c, (area[:-1] - area[1:]) / (area[:-1] + area[1:]), np.array(bells), horn, states, np.array(delays), length)
