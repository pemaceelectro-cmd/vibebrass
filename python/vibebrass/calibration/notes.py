"""Finds, for each note and each dynamic, the pressure of the mouth and the small change of length that give the wanted level and pitch.

The lips follow one rule for all notes (model/instrument.py). They sound above the resonance of the tube, more or less from one note to
another: `trim`, in cents, is what the player does about it, with the embouchure and the tuning slide. Each trial plays the note
from silence, and must also come from the harmonic below and from a little too high, so a setting that is kept is one that speaks.

With a mute the search starts from the setting of the open note. A plunger moves during a note, which the breath does not follow: it keeps the
pressure of the open note, and only the pitch is sought.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields

import numpy as np

from ..dsp import brass_kernel as kernel
from ..dsp.air_column import FS
from ..dsp.voice import Voice
from ..model.bore import C
from ..model.instrument import LAYERS
from . import measure

HELD = 0.3                              # s, the end of a trial, which is measured
TRIALS = 14
PITCH_CENTS, LEVEL_DB = 1.0, 0.3        # good enough
SLUR_CENTS = 10.0
TOO_HIGH = 1.02                         # the lips must also come down to the note from there: otherwise a loud attack can throw them to the harmonic above
LIFTS = (0.0, 0.02, 0.04, 0.06, -0.01, -0.02, 0.07, 0.08, 0.10, 0.03, 0.05, 0.12)     # tried in turn
LAST_LIFTS = (0.01, 0.005, 0.015)        # only if none of these does: some stopped notes of a horn speak between two of them,
LAST_MUTED_LIFTS = (-0.005, -0.015)     # and some high notes with a plunger just under the open one
TUBA_LIFTS = (0.0, 0.02, 0.04, 0.06, -0.02, *LIFTS[6:])       # its slurs click less so
MUTED_LIFTS = (0.0, -0.02, 0.02, -0.03, 0.01, 0.03, 0.04, 0.06, -0.01, 0.05, 0.08, 0.10, -0.05)      # after that of the open note
WORST_CENTS, WORST_DB, LARGEST_TRIM, LARGEST_STEP = 3.0, 1.0, 120.0, 60.0     # a note beyond these is on another harmonic, or does not hold


CHOKED_DB = -11.0                       # a closed plunger takes less than this away from the level
MUTED_TRIM = -45.0                      # cents, against the open note: where the search starts
SHORTER_TRIM = 60.0                     # cents: a muted note that needs its tube so much shorter than the open one is on another harmonic
LARGEST_MUTED_TRIM = 170.0              # a mute raises the resonances, and the player pulls the tuning slide


class CalibrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Calibration:
    """Tables [row, layer], a row for each of `instrument.ways`: the first are the notes from the lowest. No pressure: this way does not speak."""
    pressure: np.ndarray                # Pa in the mouth
    trim: np.ndarray                    # cents, positive: shorter tube
    error_cents: np.ndarray
    error_db: np.ndarray                # with a plunger, what it changes to the level
    centroid: np.ndarray                # Hz
    rise: np.ndarray                    # s
    lift: np.ndarray                    # [row], added to the share of the lips


def homeward_delay(instrument, row, frequency, trim):
    """Delay of the kernel for a way of `instrument.ways`, moved by `trim` cents."""
    _, harmonic, route = instrument.ways[row]
    return instrument.air.delays[route] + 2 * instrument.beyond(row) * FS / C + harmonic * FS / frequency * (2 ** (-np.asarray(trim) / 1200) - 1)


def _frequency(instrument, row, equal=0.0):
    return instrument.frequency(instrument.ways[row][0], equal, row)


def held_controls(instrument, row, layer, pressure, trim, seconds, equal=0.0, noise=0.0, lift=0.0):
    """(controls, route) of a note with a plain attack."""
    n = int(seconds * FS / kernel.HOP) + 1
    f = _frequency(instrument, row, equal)
    c = np.zeros((kernel.CONTROLS, n))
    c[kernel.LIP_FREQUENCY], c[kernel.LIP_OPENING], c[kernel.LIP_MASS] = instrument.lips.settings(f, pressure, layer, lift)
    c[kernel.LIP_Q] = instrument.lips.quality
    c[kernel.MOUTH] = pressure * np.minimum(1, np.arange(n) * kernel.HOP / FS / 0.015)
    c[kernel.DELAY_A] = c[kernel.DELAY_B] = homeward_delay(instrument, row, f, trim)
    c[kernel.BREATH] = noise
    return c, np.full((2, n), instrument.ways[row][2], np.int64)


def play(instrument, row, layer, pressure, trim, seconds=None, **kw):
    voice = Voice(instrument.air, instrument.lips.width, instrument.brassiness, roundness=instrument.lips.roundness, stopped=instrument.stopped_brassiness)
    return voice.render(*held_controls(instrument, row, layer, pressure, trim, seconds or instrument.settling, **kw))


def _search(instrument, row, layer, pressure, trim, equal=0.0, lift=0.0, same_breath=False):
    """Best setting found: (pressure, trim, cents, dB, centroid, rise). same_breath: the pressure is given."""
    f, wanted = _frequency(instrument, row, equal), instrument.level_db(instrument.ways[row][0], layer, row)
    best, slope = None, 20.0            # dB per decade of pressure
    past = None
    for _ in range(TRIALS):
        out, cup = play(instrument, row, layer, pressure, trim, equal=equal, lift=lift)
        end = slice(-int(HELD * FS), None)
        found, steady = measure.pitch(cup[end], FS, f)
        off, db = measure.cents(max(found, 1.0), f), measure.level_db(out[end]) - wanted
        if steady < 0.8 or abs(off) > 250 or db < -25:
            pressure, trim, past = pressure * (1.0 if same_breath else 1.25), trim * 0.7 - 5, None      # no sound, or another harmonic
            continue
        if same_breath and db < CHOKED_DB:
            pressure, past = pressure * 1.12, None      # the note hardly speaks: it does need more breath
            continue
        score = abs(off) / PITCH_CENTS + abs(db) / LEVEL_DB * (not same_breath)
        if best is None or score < best[0]:
            best = score, pressure, trim, off, db, measure.centroid(out[end], FS), measure.rise_time(out, FS)
        if abs(off) < PITCH_CENTS and (same_breath or abs(db) < LEVEL_DB):
            break
        here = np.log10(pressure)
        if past and abs(here - past[0]) > 1e-3:
            slope = np.clip((db - past[1]) / (here - past[0]), 8.0, 60.0)
        past = here, db
        if not same_breath:
            pressure *= 10 ** np.clip(-db / slope, -0.3, 0.3)
        trim -= off
    return best and best[1:]


def _off_after_slur(instrument, row, layer, found, lift, other=0.9):
    """Cents by which the note is missed when the lips rise to it from `other` times their frequency, as in a slur from a lower harmonic."""
    controls, route = held_controls(instrument, row, layer, found[0], found[1], instrument.settling, lift=lift)
    t = np.arange(controls.shape[1]) * kernel.HOP / FS
    controls[kernel.LIP_FREQUENCY] *= other ** np.clip(1 - (t - 0.3) / 0.02, 0, 1)
    cup = Voice(instrument.air, instrument.lips.width, instrument.brassiness, roundness=instrument.lips.roundness, stopped=instrument.stopped_brassiness).render(controls, route)[1]
    f = _frequency(instrument, row)
    heard, steady = measure.pitch(cup[-int(0.2 * FS):], FS, f)
    return abs(measure.cents(max(heard, 1.0), f)) if steady > 0.9 else np.inf


SILENT = (0.0,) * 6                     # a setting that does not speak


def _attempt(instrument, row, lift, layers, start=None):
    """(settings of each layer, cents by which it is missed from another pitch), or None. start: the settings of the same way without a mute."""
    settings, pressure, trim = [], 1200.0, -20.0
    plunger = start is not None and len(instrument.mutes[instrument.fitting(instrument.ways[row][2])[0]].openings) > 1
    for layer in layers:
        if start is not None:
            pressure, trim = start[len(settings)][0], start[len(settings)][1] + (settings[-1][1] - start[len(settings) - 1][1] if settings else 0.0 if plunger else MUTED_TRIM)
        found = _search(instrument, row, layer, pressure, trim, lift=lift, same_breath=plunger)
        if found is None or abs(found[2]) > WORST_CENTS or abs(found[3]) > WORST_DB and not plunger \
                or abs(found[1]) > (LARGEST_TRIM if start is None else LARGEST_MUTED_TRIM) \
                or start is not None and not plunger and found[1] > start[len(settings)][1] + SHORTER_TRIM \
                or (settings and abs(found[1] - settings[-1][1]) > LARGEST_STEP):
            return None
        settings.append(found)
        pressure, trim = found[0] * 1.5, found[1]
    return settings, max(_off_after_slur(instrument, row, layer, found, lift, other) for layer, found in zip(layers, settings) for other in (0.9, TOO_HIGH))


def _lifts_for(instrument, first, most):
    usual = MUTED_LIFTS if first else TUBA_LIFTS if instrument.kind == "tuba" else LIFTS
    return (*first, *(lift for lift in usual if lift not in first), *(lift + d for lift in first for d in (0.005, 0.010)))[:most]


def settle(instrument, row, layers=range(len(LAYERS)), bare=None):
    """(settings of each layer, lift) of one way, or None if it does not speak. bare: what this gave for the same way without a mute."""
    start, first = (bare[0], (bare[1],)) if bare else (None, ())
    near = []
    other = bool(bare) and instrument.bare(row)[0] >= len(instrument.notes)       # a way that only a glissando needs
    usual = _lifts_for(instrument, first, 4 if other else None)
    last = LAST_LIFTS if not bare else () if other else [first[0] + d for d in LAST_MUTED_LIFTS]
    for k, lift in enumerate((*usual, *last)):
        if k >= len(usual) and near:
            break
        if (found := _attempt(instrument, row, lift, layers, start)) is not None:
            if found[1] < SLUR_CENTS:
                return found[0], lift
            near.append((found[1], lift, found[0]))
    if not near:
        return None
    _, lift, settings = min(near)       # it speaks after the tongue; a slur has the buzz of the lips to help it (performance/player.py)
    return settings, lift


def calibrate(instrument, tell=None, workers=None, notes=None, layers=range(len(LAYERS)), known=None, again=None):
    """`Calibration` of the instrument, of all its ways or of the usual ones of `notes`. tell: called with a text and a share from 0 to 1.
    known: a calibration of the same instrument, which is kept, except for the mutes named in `again`: all of them by default."""
    rows, layers = list(range(len(instrument.ways))) if notes is None else [n - instrument.lowest for n in notes], list(layers)
    instrument.air                      # computed once, before the threads

    def one(row):
        bare, fitting = instrument.bare(row)
        name = instrument.fittings[fitting][0]
        if known is not None and not (name if again is None else name in again):
            return [tuple(float(getattr(known, f.name)[row, layer]) for f in fields(Calibration)[:6]) for layer in layers], float(known.lift[row])
        if fitting and not done[bare][0][0][0]:
            return done[bare][0], 0.0
        found = settle(instrument, row, layers, done[bare] if fitting else None)
        if found is None:
            if row >= len(instrument.notes):
                return [SILENT] * len(layers), 0.0       # another way of a note, which will not be used
            raise CalibrationError(f"{instrument.name}: note {instrument.ways[row][0]} does not speak at every dynamic")
        return found

    out, lifts, done = [], [], {}
    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        for part in ([row for row in rows if not instrument.bare(row)[1]], [row for row in rows if instrument.bare(row)[1]]):
            for row, (settings, lift) in zip(part, pool.map(one, part)):
                out.append(settings)
                lifts.append(lift)
                done[row] = settings, lift
                if tell:
                    tell(f"note {instrument.ways[row][0]}", len(out) / len(rows))
    x = np.array(out)
    return Calibration(*(x[:, :, k] for k in range(6)), np.array(lifts))
