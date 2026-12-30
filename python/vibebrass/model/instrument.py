"""A valved brass instrument and the lips that play it: what to finger, which pitch to expect, how to set the lips."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ..dsp import air_column
from .bore import C, Bore

# Semitones below the open tube -> valves, by number. The usual fingerings: 1 lowers by a tone, 2 by a semitone, 3 by a tone and a half.
VALVES = ((), (2,), (1,), (1, 2), (2, 3), (1, 3), (1, 2, 3))
HARMONICS = (2, 3, 4, 5, 6, 8, 9, 10)               # the 7th is too flat to be used
LAYERS = ("pp", "p", "mf", "f", "ff")


class OutOfRange(ValueError):
    """A note that the instrument does not have."""


def equal_frequency(note, a4=440.0):
    return a4 * 2 ** ((np.asarray(note, float) - 69) / 12)


@dataclass(frozen=True)
class Lips:
    """How a player sets the lips, whatever the note.

    With f the note, the lips resonate at a share of f and have a mass per area of `mass` (REFERENCE / f). They are opened at rest by
    `tension` times the displacement that the pressure of the mouth gives them. The share falls from pp to ff: lower lips open more, for
    a brighter sound."""
    ratio_soft: float = 0.79
    ratio_loud: float = 0.725
    mass: float = 4.0                   # kg/m2, at REFERENCE Hz
    tension: float = 0.25
    quality: float = 12.0
    width: float = 0.012                # m

    REFERENCE = 233.08

    def settings(self, f, pressure, layer, lift=0.0):
        """(frequency Hz, opening m, mass per area kg/m2). layer: 0 is pp, 4 is ff. lift: added to the share for a note that asks for it."""
        own = f * (lift + self.ratio_soft + (self.ratio_loud - self.ratio_soft) * layer / (len(LAYERS) - 1))
        mass = self.mass * self.REFERENCE / f
        return own, self.tension * pressure / (mass * (2 * np.pi * own) ** 2), mass


@dataclass(frozen=True)
class Instrument:
    id: str
    name: str
    bore: Bore
    lips: Lips
    open_note: float                    # MIDI note of the fundamental of the open tube, which is not played
    lowest: int
    highest: int
    a4: float = 440.0
    slide_use: float = 0.5              # share of the error of 1+3 and 1+2+3 that the player corrects with the slide of the third valve
    brassiness: float = 1.0             # 1: that of air
    levels_db: tuple = (80.0, 86.0, 92.0, 98.0, 104.0)     # sound pressure at 1 m on the axis for each of LAYERS, in the middle of the range
    level_slope_db: float = 2.0         # per octave
    breath_noise: float = 0.02
    valve_noise_db: float = 48.0        # sound pressure at 1 m of a valve that lands

    @property
    def notes(self):
        return range(self.lowest, self.highest + 1)

    def fingering(self, note):
        """(harmonic, semitones added by the valves): the one that adds the least tube."""
        if not self.lowest <= note <= self.highest or note != int(note):
            raise OutOfRange(f"{self.name}: note {note} is outside {self.lowest} to {self.highest}")
        found = [(round(self.open_note + 12 * np.log2(n)) - note, n) for n in HARMONICS]
        found = [(drop, n) for drop, n in found if 0 <= drop < len(VALVES)]
        if not found:
            raise OutOfRange(f"{self.name}: no fingering for note {note}")
        drop, harmonic = min(found)
        return harmonic, drop

    @cached_property
    def sounding_length(self):
        """m, of the open tube as its harmonics tell it."""
        return C / (2 * float(equal_frequency(self.open_note, self.a4)))

    @cached_property
    def valve_lengths(self):
        """m, for 0 to 6 semitones. The valves 1, 2 and 2+3 are in tune; the other combinations are too short, as on any instrument."""
        exact = self.sounding_length * (2 ** (np.arange(len(VALVES)) / 12) - 1)
        slides = {2: exact[1], 1: exact[2], 3: exact[4] - exact[1]}
        own = np.array([sum(slides[v] for v in valves) for valves in VALVES])
        third = np.array([1 in valves and 3 in valves for valves in VALVES])
        return own + third * self.slide_use * (exact - own)

    def natural_cents(self, note):
        """Offset from equal temperament: whole harmonics, and the lengths of the valves."""
        harmonic, drop = self.fingering(note)
        f = harmonic * C / (2 * (self.sounding_length + self.valve_lengths[drop]))
        return 1200 * np.log2(f / equal_frequency(note, self.a4))

    def frequency(self, note, equal=0.0):
        """Hz. equal: 0, the natural pitch of the instrument; 1, equal temperament."""
        return float(equal_frequency(note, self.a4) * 2 ** ((1 - equal) * self.natural_cents(note) / 1200))

    def level_db(self, note, layer):
        middle = 0.5 * (self.lowest + self.highest)
        return float(np.interp(layer, range(len(LAYERS)), self.levels_db)) + self.level_slope_db * (note - middle) / 12

    @cached_property
    def air(self):
        return air_column.design(self.bore, self.valve_lengths)
