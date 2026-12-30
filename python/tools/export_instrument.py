"""Calibrates instruments and writes their .vbinst files: python python/tools/export_instrument.py trumpet_bb"""
import argparse
import time

from vibebrass.calibration.notes import calibrate
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.library import Library

if __name__ == "__main__":
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("instruments", nargs="+", help="ids of presets")
    ask.add_argument("--folder", default=container.FOLDER, type=type(container.FOLDER))
    chosen = ask.parse_args()
    library = Library()
    for id_ in chosen.instruments:
        begin, doc = time.time(), library.load("instrument", id_)
        instrument = library.build(doc)
        found = calibrate(instrument, lambda text, share: print(f"\r{100 * share:3.0f} %  {text}", end="", flush=True))
        chosen.folder.mkdir(parents=True, exist_ok=True)
        path = chosen.folder / (id_ + container.SUFFIX)
        size = instrument_file.write(path, doc, instrument, found)
        print(f"\r{path}: {size / 1e3:.0f} kB, {time.time() - begin:.0f} s, pitch within {abs(found.error_cents).max():.1f} cents, "
              f"level within {abs(found.error_db).max():.1f} dB")
