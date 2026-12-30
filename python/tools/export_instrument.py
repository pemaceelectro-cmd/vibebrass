"""Calibrates instruments and writes their .vbinst files: python python/tools/export_instrument.py trumpet_bb"""
import argparse
import time

import numpy as np

from vibebrass.calibration.notes import calibrate
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.library import Library

if __name__ == "__main__":
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("instruments", nargs="+", help="ids of presets")
    ask.add_argument("--folder", default=container.FOLDER, type=type(container.FOLDER))
    ask.add_argument("--keep", action="store_true", help="only the mutes changed: keep the settings of the other notes, from the file already there")
    ask.add_argument("--again", nargs="+", metavar="MUTE", help="with --keep: only these mutes changed")
    chosen = ask.parse_args()
    library = Library()
    for id_ in chosen.instruments:
        begin, doc = time.time(), library.load("instrument", id_)
        instrument = library.build(doc)
        known = instrument_file.calibration(chosen.folder / (id_ + container.SUFFIX)) if chosen.keep else None
        found = calibrate(instrument, lambda text, share: print(f"\r{100 * share:3.0f} %  {text}", end="", flush=True), known=known, again=chosen.again)
        chosen.folder.mkdir(parents=True, exist_ok=True)
        path = chosen.folder / (id_ + container.SUFFIX)
        steady = [instrument.fitting(way[2])[0] != "plunger" for way in instrument.ways]
        size = instrument_file.write(path, doc, instrument, found)
        print(f"\r{path}: {size / 1e3:.0f} kB, {time.time() - begin:.0f} s, pitch within {abs(found.error_cents).max():.1f} cents, "
              f"level within {abs(found.error_db[steady]).max():.1f} dB, {np.sum(found.pressure.min(axis=1) == 0)} ways do not speak")
