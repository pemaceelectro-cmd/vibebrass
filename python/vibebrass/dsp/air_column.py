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
MUTED_TAPS = {BELL_TAPS: (2048, 1024), LONG_BELL_TAPS: (3072, 1536), WIDE_BELL_TAPS: (4096, 2048)}     # the cavity of a mute rings for longer than the bell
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


def _padded(h, size):
    return np.pad(h, (0, size - len(h)))


@dataclass(frozen=True)
class AirColumn:
    constants: np.ndarray               # as in the kernel, lip width and steepening left to the player
    scatter: np.ndarray                 # [cell]
    bells: np.ndarray                   # [valves, tap]
    horn: np.ndarray                    # [state of the bell, tap]: as it is, stopped by a hand on a horn, then with each mute
    states: np.ndarray                  # [valves], state of the bell
    reach: np.ndarray                   # [state of the bell, 2], taps in use of bells and of horn
    delays: np.ndarray                  # [valves], samples, homeward
    length: float                       # m: way of the sound where it gets steeper

    def constants_for(self, lip_width, brassiness, roundness=0.0, stopped=None):
        """roundness: m Hz, times the frequency of the lips. stopped: brassiness while the hand stops the bell, when it is another."""
        c = np.r_[self.constants, roundness, 0.0]
        c[kernel.LIP_WIDTH] = lip_width
        whole = STEEP * self.length / (acoustics.RHO * acoustics.C ** 3) * FS / kernel.SEGMENTS
        c[kernel.STEEPENING], c[kernel.STOPPED_STEEPENING] = brassiness * whole, (brassiness if stopped is None else stopped) * whole
        return c


def design(bore, extras, fittings=({},), states=None):
    """extras: length that each combination of valves adds to the tube, m. fittings: options of `bell_waves`, a hand or a mute. states: which of them goes
    with each of extras."""
    states = np.zeros(len(extras), np.int64) if states is None else np.asarray(states, np.int64)
    f = np.fft.rfftfreq(SIZE, 1 / FS)
    f[0] = 1e-3
    step = acoustics.C / FS
    radii = bore.mouthpipe(step)
    area = np.pi * np.r_[radii, bore.tube_radius] ** 2
    whole = len(radii) * step - bore.backbore_length - bore.leadpipe_length       # what rounding took from the tube
    outward = bore.tube_length - whole
    waves = [acoustics.bell_waves(bore, f, **fitting) for fitting in fittings]
    # The losses of the mouthpipe are given to the tube.
    narrow = np.sum(step / radii)
    root = acoustics.LOSS * np.sqrt(f) * (1 + 1j)
    bells, delays = [], []
    bell_taps, horn_taps = (BELL_TAPS, HORN_TAPS) if bore.bell_length <= SHORT_BELL else (LONG_BELL_TAPS, LONG_HORN_TAPS) if bore.bell_length <= LONG_BELL \
        else (WIDE_BELL_TAPS, WIDE_HORN_TAPS)
    reach = np.array([MUTED_TAPS[bell_taps] if getattr(fitting.get("mute"), "rings", False) else (bell_taps, horn_taps) for fitting in fittings])
    longest = reach.max(axis=0)
    for extra, state in zip(extras, states):
        way = 2 * ((bore.tube_length + extra) / bore.tube_radius + narrow)
        bells.append(_padded(_impulse(waves[state][0] * np.exp(-root * way), f, reach[state, 0]), longest[0]))
        segment = outward / step / kernel.SEGMENTS
        delays.append((2 * (outward + extra)) / step - kernel.SEGMENTS * segment - SHIFT)
    # In the bell the wave spreads, and soon stops getting steeper. The valves are left out.
    length = bore.tube_length + bore.leadpipe_length + 0.25 * bore.bell_length
    horn = []
    for (_, transmittance), (_, taps) in zip(waves, reach):
        heard = _impulse(transmittance * np.exp(-root * (bore.tube_length / bore.tube_radius + narrow)), f, taps, max(0, int(bore.bell_length / step) - HEAD))
        if bore.bell_length > LONG_BELL or taps != horn_taps:       # a steady flow is not heard: what the end of the response cut would let it through
            window = np.hanning(taps + 2)[1:-1]
            heard -= heard.sum() * window / window.sum()
        horn.append(_padded(heard, longest[1]))
    c = np.zeros(kernel.ROUNDNESS)              # which is left to the player
    c[kernel.COMPLIANCE], c[kernel.INERTANCE] = bore.compliance, bore.inertance
    c[kernel.FIRST_IMPEDANCE] = acoustics.RHO * acoustics.C / area[0]
    c[kernel.SEGMENT_DELAY] = outward / step / kernel.SEGMENTS
    c[kernel.DENSITY], c[kernel.THROAT_AREA] = acoustics.RHO, np.pi * bore.throat_radius ** 2
    c[kernel.ROUTES] = np.count_nonzero(states == states[-1])
    return AirColumn(c, (area[:-1] - area[1:]) / (area[:-1] + area[1:]), np.array(bells), np.array(horn), states, reach,
                     np.array(delays), length)
