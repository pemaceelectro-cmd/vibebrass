"""One calibrated instrument in one `.vbinst` file: all that a player needs, with nothing left to compute."""
from __future__ import annotations

import json
from dataclasses import fields

import numpy as np

from .. import __version__
from ..calibration.notes import Calibration
from ..dsp import brass_kernel as kernel
from ..dsp.air_column import FS, AirColumn
from ..presets import instruments
from ..presets.library import check_envelope, text_of
from . import container

AIR = tuple(f.name for f in fields(AirColumn))
TABLES = tuple(f.name for f in fields(Calibration))


def entries(doc, instrument, calibration):
    out = {"id": instrument.id, "name": instrument.name, "program": __version__, "kind": "valved", "preset": text_of(doc),
           "fs": float(FS), "hop": kernel.HOP, "segments": kernel.SEGMENTS, "lowest": instrument.lowest, "highest": instrument.highest}
    out |= {f"air/{n}": getattr(instrument.air, n) for n in AIR}
    out |= {f"notes/{n}": getattr(calibration, n) for n in TABLES}
    out["notes/fingering"] = np.array([instrument.fingering(n) for n in instrument.notes])
    out["notes/frequency"] = np.array([[instrument.frequency(n, e) for e in (0.0, 1.0)] for n in instrument.notes])
    return out


def write(path, doc, instrument, calibration):
    return container.write(path, entries(doc, instrument, calibration))


def read(path):
    """(preset, instrument, calibration), ready to play."""
    e = container.read(path)
    try:
        doc = check_envelope(json.loads(e["preset"]))
        if float(e["fs"]) != FS or int(e["hop"]) != kernel.HOP or int(e["segments"]) != kernel.SEGMENTS:
            raise container.FileError("this file was made for another engine: export the instrument again")
        instrument = instruments.build(doc)
        # What was computed is used as it is, not computed again.
        instrument.__dict__["air"] = AirColumn(**{n: e[f"air/{n}"].copy() if e[f"air/{n}"].ndim else float(e[f"air/{n}"]) for n in AIR})
        return doc, instrument, Calibration(**{n: e[f"notes/{n}"].copy() for n in TABLES})
    except (KeyError, json.JSONDecodeError) as error:
        raise container.FileError(f"this file is not complete: {error}") from error
