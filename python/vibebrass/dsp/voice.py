"""One player: the state of the audio loop and its constants."""
from __future__ import annotations

import numpy as np

from . import brass_kernel as kernel
from .air_column import FS

REFERENCE = 233.08


class Voice:
    def __init__(self, air, lip_width, brassiness, seed=1, roundness=0.0, stopped=None):
        self.air, self.constants = air, air.constants_for(lip_width, brassiness, REFERENCE * roundness, stopped)
        self.seed = seed
        self.reset()

    def reset(self):
        self.state = kernel.new_state(len(self.air.scatter), self.air.bells.shape[1])
        self.state[0][1] ^= int(self.seed) * 0x9E3779B97F4A7C1 & 0x7FFFFFFFFFFFFFF

    def process(self, out, mouthpiece, controls, route, start=0):
        """Fill `out` and `mouthpiece`; controls and route begin at sample 0 of the piece, `out` at sample `start`."""
        kernel.process(out, mouthpiece, start, len(out), controls, route, self.constants, self.air.scatter, self.air.bells, self.air.horn, self.air.states, self.air.reach,
                       float(FS), *self.state)

    def render(self, controls, route):
        """(pressure at 1 m, pressure in the cup), Pa, at FS, as long as the controls."""
        n = (controls.shape[1] - 1) * kernel.HOP
        out, mouthpiece = np.zeros(n), np.zeros(n)
        self.process(out, mouthpiece, np.ascontiguousarray(controls), np.ascontiguousarray(route))
        return out, mouthpiece
