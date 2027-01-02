"""Instruments ready to play from their presets, saved or not: only the notes that are asked for are calibrated, and once.

The calibration of a note depends on the bore, the lips and what the player aims at, and on the mute if there is one. What was found is kept under a digest of these
values: a change of the noises, of the name or of one mute costs nothing for the other notes. The instruments given with the program are read from their files.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np

from ..model.instrument import LAYERS
from ..plugin import container, instrument_file
from ..presets import instruments
from ..presets.library import user_folder
from ..progress import Step
from .notes import SILENT, Calibration, settle

UNHEARD = (("sound", "breath_noise"), ("sound", "valve_noise_db"), ("slide", "slide_noise_db"))     # they change no calibration
SOURCES = ("dsp/brass_kernel.py", "dsp/air_column.py", "model/bore.py", "model/instrument.py", "model/mutes.py", "calibration/notes.py", "calibration/measure.py")
TABLES = tuple(f.name for f in fields(Calibration))
KEPT = 8                                # air columns kept in memory


def _engine():
    """Changes with the code that a calibration depends on."""
    root, digest = Path(__file__).resolve().parents[1], hashlib.sha256()
    for name in SOURCES:
        digest.update((root / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def _digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:32]


def digests(doc):
    """{"": digest of the instrument without a mute, name: digest of each mute on it}."""
    p = copy.deepcopy(doc["parameters"])
    mutes = p.pop("mutes", {})
    for group, name in UNHEARD:
        p.get(group, {}).pop(name, None)
    open_ = _digest(p)
    return {"": open_, **{name: _digest(open_, name, mute) for name, mute in mutes.items()}}


def _way(instrument, row):
    """What names a row, whatever the other mutes of the instrument: note, harmonic, route without a mute, opening in hundredths."""
    bare, fitting = instrument.bare(row)
    return (*map(int, instrument.bare_ways[bare]), round(100 * instrument.fittings[fitting][1]))


@dataclass(frozen=True)
class Ready:
    instrument: object
    calibration: Calibration            # rows that were not asked for have no pressure, like those that do not speak
    silent: tuple                       # notes asked for that do not speak at every dynamic: (note, mute)


class Bank:
    def __init__(self, folder=None, files=container.FOLDER):
        """folder: where what was found is kept. files: folder of the .vbinst files."""
        self.folder, self.files = Path(folder) if folder else user_folder() / "cache", Path(files)
        self.engine, self.found, self.airs, self.given = _engine(), {}, {}, None

    # What is known
    def _given(self):
        """{digest without a mute: (path, digests)} of the instruments given with the program."""
        if self.given is None:
            self.given = {}
            for path in sorted(self.files.glob(f"*{container.SUFFIX}")):
                try:
                    known = digests(json.loads(container.read(path)["preset"]))
                except (container.FileError, OSError, KeyError, ValueError):
                    continue            # it will be calibrated again
                self.given[known[""]] = path, known
        return self.given

    def _read_given(self, open_):
        """The rows of a given instrument, and its air column."""
        path, known = self._given()[open_]
        try:
            _, instrument, calibration = instrument_file.read(path)
        except (container.FileError, OSError):
            del self.given[open_]
            return
        values = np.stack([getattr(calibration, n) for n in TABLES[:6]], -1)
        for row, way in enumerate(instrument.ways):
            key = known[instrument.fitting(way[2])[0]]
            self.found.setdefault(key, {})[_way(instrument, row)] = values[row], (float(calibration.lift[row]), float(calibration.sink[row]))
        self.airs[tuple(sorted(known.values()))] = instrument.air

    def _path(self, key):
        return self.folder / f"{_digest(self.engine, key)}.npz"

    def _table(self, key, open_):
        """{way: (settings [layer, 6], (lift, sink))}."""
        if key not in self.found and open_ in self._given():
            self._read_given(open_)
        if key not in self.found:
            self.found[key] = self._load(key)
        return self.found[key]

    def _load(self, key):
        try:
            with np.load(self._path(key)) as kept:
                return {tuple(map(int, way)): (value, tuple(map(float, lips))) for way, value, lips in zip(kept["ways"], kept["values"], kept["lips"], strict=True)
                        if value.shape == (len(LAYERS), 6)}
        except Exception:                                   # noqa: BLE001  nothing there, or a damaged file: it is made again
            return {}

    def _keep(self, key):
        """Written with what another process may have found in between. A disk that is full only costs time later."""
        table = self._load(key) | self.found[key]
        path = self._path(key)
        temporary = path.with_name(f".{path.stem}.{os.getpid()}.npz")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(temporary, ways=np.array(list(table)), values=np.array([v for v, _ in table.values()]), lips=np.array([x for _, x in table.values()]))
            os.replace(temporary, path)
        except OSError:
            temporary.unlink(missing_ok=True)

    # What is asked for
    def _instrument(self, doc, mutes):
        """With the mutes asked for only, since each asks for its own responses of the bell. With all of them if they are known."""
        whole, keys = instruments.build(doc), digests(doc)
        self._table(keys[""], keys[""])
        every = tuple(sorted(keys.values()))
        if every not in self.airs:
            whole = replace(whole, mutes={name: m for name, m in whole.mutes.items() if name in mutes})
            every = tuple(sorted(keys[name] for name in ("", *whole.mutes)))
        if every in self.airs:
            whole.__dict__["air"] = self.airs[every]
        else:
            self.airs[every] = whole.air
            while len(self.airs) > KEPT:
                del self.airs[next(iter(self.airs))]
        return whole, keys

    def knows(self, doc, mute):
        """Whether every note with this mute is calibrated."""
        keys = digests(doc)
        self._table(keys[""], keys[""])
        instrument = instruments.build(doc)
        table = self._table(keys[mute], keys[""])
        return all(_way(instrument, row) in table for row, way in enumerate(instrument.ways)
                   if instrument.bare(row)[0] < len(instrument.notes) and instrument.fitting(way[2])[0] == mute)

    def ready(self, doc, notes=None, mutes=(), every=False, tell=lambda step: None, workers=None):
        """`Ready`. notes: those to be played, as they sound; None: all. mutes: to be used as well, besides the bell as it is.
        every: also the ways to play that only glissandos need. PresetError if the preset cannot be used."""
        instrument, keys = self._instrument(doc, set(mutes))
        usual, bare = len(instrument.notes), set()
        for row, way in enumerate(instrument.bare_ways):
            if (notes is None or way[0] in notes) and (every or row < usual or instrument.stopped(way[2])):
                bare.add(row)
        rows = [row for row in range(len(instrument.ways)) if instrument.bare(row)[0] in bare and instrument.fitting(instrument.ways[row][2])[0] in ("", *mutes)]
        table = {row: self._table(keys[name], keys[""]) for row in rows for name in (instrument.fitting(instrument.ways[row][2])[0],)}
        missing = [row for row in rows if _way(instrument, row) not in table[row]]
        if missing:
            self._find(instrument, missing, keys, tell, workers)
        size = len(instrument.ways)
        values, lips, silent = np.zeros((size, len(LAYERS), 6)), np.zeros((size, 2)), set()
        for row in rows:
            values[row], lips[row] = table[row][_way(instrument, row)]
            if values[row, :, 0].min() <= 0 and instrument.bare(row)[0] < usual:
                silent.add((instrument.ways[row][0], instrument.fitting(instrument.ways[row][2])[0]))
        return Ready(instrument, Calibration(*(values[:, :, k] for k in range(6)), *lips.T), tuple(sorted(silent)))

    def _find(self, instrument, rows, keys, tell, workers):
        def name(row):
            return instrument.fitting(instrument.ways[row][2])[0]

        def one(row):
            bare, fitting = instrument.bare(row)
            before = None
            if fitting:
                values, lips = self.found[keys[""]][_way(instrument, bare)]
                if values[:, 0].min() <= 0:
                    return None
                before = [tuple(v) for v in values], *lips
            return settle(instrument, row, bare=before)

        done, count = 0, len(rows)
        with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
            tell(Step(f"0 of {count} notes calibrated", 0.0))
            try:
                for part in ([r for r in rows if not name(r)], [r for r in rows if name(r)]):
                    waiting = {pool.submit(one, row): row for row in part}
                    while waiting:
                        finished, _ = wait(waiting, return_when=FIRST_COMPLETED)
                        for job in finished:
                            row, found = waiting.pop(job), job.result()
                            settings, *lips = found or ([SILENT] * len(LAYERS), 0.0, 0.0)
                            self.found[keys[name(row)]][_way(instrument, row)] = np.array(settings, float), tuple(map(float, lips))
                            done += 1
                        tell(Step(f"{done} of {count} notes calibrated", done / count))
                    for key in {keys[name(row)] for row in part}:
                        self._keep(key)
            except BaseException:
                pool.shutdown(cancel_futures=True)
                for key in {keys[name(row)] for row in rows}:
                    self._keep(key)                         # what was found serves the next time
                raise
