"""An instrument ready to be played live."""
from __future__ import annotations

from dataclasses import dataclass

from ..audition import STOPPED
from ..model.instrument import FF

ARTICULATIONS = ("normal", "tenuto", "accent", "staccato", "staccatissimo", "flutter", "scoop", "rip", "fall", "doit")
OPEN = "open"
LOUD = 0.12                  # rms of a note at ff, of full scale, as in the plug-in: its peaks are four to five times higher, and fff adds 6 dB


@dataclass(frozen=True)
class Kit:
    instrument: object
    calibration: object
    bells: tuple             # what the bell can hold: open, the mutes, stopped
    ready: frozenset         # those that are calibrated
    silent: tuple            # (note, mute) that do not speak

    articulations = ARTICULATIONS

    @property
    def kind(self):
        return self.instrument.kind

    @property
    def lowest(self):
        return self.instrument.lowest

    @property
    def highest(self):
        return self.instrument.highest

    @property
    def gain(self):
        """From Pa to full scale."""
        return LOUD / (2e-5 * 10 ** (self.instrument.levels_db[FF] / 20))

    @property
    def controls(self):
        return ("breath", "vibrato", "automatic vibrato", "vibrato rate", "brightness", *(["hand"] if "plunger" in self.bells else []))


def load(bank, doc, mutes=(), tell=lambda step: None, workers=None):
    """Kit of a preset. mutes: those that must be ready; the others are too when nothing has to be computed for them."""
    named = tuple(doc["parameters"].get("mutes", {}))
    ready = tuple(m for m in named if m in mutes or bank.knows(doc, m))
    found = bank.ready(doc, mutes=ready, tell=tell, workers=workers)
    horn = (STOPPED,) if found.instrument.kind == "horn" else ()
    return Kit(found.instrument, found.calibration, (OPEN, *named, *horn), frozenset((OPEN, *ready, *horn)), found.silent)
