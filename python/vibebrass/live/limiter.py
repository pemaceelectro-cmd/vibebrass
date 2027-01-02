"""The last step of the live sound: full scale is never passed, and the wave keeps its shape. The gain goes down just before a peak, on both sides at once, so that a loud note gets
softer instead of being distorted. Below the ceiling nothing changes, except for the delay. The plug-in has its own (cpp/adapters/Limiter.h), which does the same."""
from __future__ import annotations

import numpy as np
from numba import njit

CEILING = 0.97                          # of full scale
AHEAD = 0.0015                          # s: how much sooner the gain goes down, and the delay
HOLD, BACK = 0.03, 0.15                 # s: a low note must not move the gain at each of its periods
AT, HELD, GAIN = range(3)


@njit(cache=True, nogil=True)
def _limit(x, sound, gains, needed, state, hold, back):
    """x [side, sample], in place. Returns how many samples came out softer."""
    ahead, at, held, gain, softer = len(gains), int(state[AT]), int(state[HELD]), state[GAIN], 0
    for i in range(x.shape[1]):
        size = max(abs(x[0, i]), abs(x[1, i]))
        needed[at] = CEILING / size if size > CEILING else 1.0
        least = needed.min()                            # that the samples on their way need
        if least <= gain:
            if least < 1:
                held = hold
            gain = least
        elif held > 0:
            held -= 1
        else:
            gain = min(least, gain + back * (1 - gain))
            if gain > 1 - 1e-6:
                gain = least
        gains[at] = gain
        mean = gains.mean()                             # goes down in a straight line, and is there when the peak comes out
        softer += mean < 1 - 1e-9
        for side in range(2):
            x[side, i], sound[side, at] = sound[side, at] * mean, x[side, i]
        at = (at + 1) % ahead
    state[AT], state[HELD], state[GAIN] = at, held, gain
    return softer


class Limiter:
    def __init__(self, fs):
        ahead = max(1, round(AHEAD * fs))
        self.sound, self.gains, self.needed = np.zeros((2, ahead)), np.ones(ahead), np.ones(ahead)
        self.state, self.hold, self.back = np.array([0.0, 0.0, 1.0]), int(HOLD * fs), 1 - np.exp(-1 / (BACK * fs))

    def process(self, x):
        """x [side, sample], in place. Returns how many samples came out softer."""
        return _limit(x, self.sound, self.gains, self.needed, self.state, self.hold, self.back)
