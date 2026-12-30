"""Finds, for each note and each dynamic, the pressure of the mouth and the small change of length that give the wanted level and pitch.

The lips follow one rule for all notes (model/instrument.py). They sound above the resonance of the tube, more or less from one note to
another: `trim`, in cents, is what the player does about it, with the embouchure and the tuning slide. Each trial plays the note
from silence, and must also come from the harmonic below, so a setting that is kept is one that speaks.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..dsp import brass_kernel as kernel
from ..dsp.air_column import FS
from ..dsp.voice import Voice
from ..model.instrument import LAYERS
from . import measure

SECONDS, HELD = 0.7, 0.3                # of a trial, and its end that is measured
TRIALS = 14
PITCH_CENTS, LEVEL_DB = 1.0, 0.3        # good enough
SLUR_CENTS = 8.0
LIFTS = (0.0, 0.02, 0.04, 0.06, -0.02)  # tried in turn
WORST_CENTS, WORST_DB, LARGEST_TRIM, LARGEST_STEP = 3.0, 1.0, 120.0, 45.0     # a note beyond these is on another harmonic, or does not hold


class CalibrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Calibration:
    """Tables [note, layer], from the lowest note of the instrument."""
    pressure: np.ndarray                # Pa in the mouth
    trim: np.ndarray                    # cents, positive: shorter tube
    error_cents: np.ndarray
    error_db: np.ndarray
    centroid: np.ndarray                # Hz
    rise: np.ndarray                    # s
    lift: np.ndarray                    # [note], added to the share of the lips


def homeward_delay(instrument, note, frequency, trim):
    """Delay of the kernel for a note, moved by `trim` cents."""
    harmonic, drop = instrument.fingering(note)
    return instrument.air.delays[drop] + harmonic * FS / frequency * (2 ** (-np.asarray(trim) / 1200) - 1)


def held_controls(instrument, note, layer, pressure, trim, seconds, equal=0.0, noise=0.0, lift=0.0):
    """(controls, route) of a note with a plain attack."""
    n = int(seconds * FS / kernel.HOP) + 1
    f = instrument.frequency(note, equal)
    c = np.zeros((kernel.CONTROLS, n))
    c[kernel.LIP_FREQUENCY], c[kernel.LIP_OPENING], c[kernel.LIP_MASS] = instrument.lips.settings(f, pressure, layer, lift)
    c[kernel.LIP_Q] = instrument.lips.quality
    c[kernel.MOUTH] = pressure * np.minimum(1, np.arange(n) * kernel.HOP / FS / 0.015)
    c[kernel.DELAY_A] = c[kernel.DELAY_B] = homeward_delay(instrument, note, f, trim)
    c[kernel.BREATH] = noise
    return c, np.full((2, n), instrument.fingering(note)[1], np.int64)


def play(instrument, note, layer, pressure, trim, seconds=SECONDS, **kw):
    voice = Voice(instrument.air, instrument.lips.width, instrument.brassiness)
    return voice.render(*held_controls(instrument, note, layer, pressure, trim, seconds, **kw))


def _search(instrument, note, layer, pressure, trim, equal=0.0, lift=0.0):
    """Best setting found: (pressure, trim, cents, dB, centroid, rise)."""
    f, wanted = instrument.frequency(note, equal), instrument.level_db(note, layer)
    best, slope = None, 20.0            # dB per decade of pressure
    past = None
    for _ in range(TRIALS):
        out, cup = play(instrument, note, layer, pressure, trim, equal=equal, lift=lift)
        end = slice(-int(HELD * FS), None)
        found, steady = measure.pitch(cup[end], FS, f)
        off, db = measure.cents(max(found, 1.0), f), measure.level_db(out[end]) - wanted
        if steady < 0.8 or abs(off) > 250 or db < -25:
            pressure, trim, past = pressure * 1.25, trim * 0.7 - 5, None      # no sound, or another harmonic
            continue
        score = abs(off) / PITCH_CENTS + abs(db) / LEVEL_DB
        if best is None or score < best[0]:
            best = score, pressure, trim, off, db, measure.centroid(out[end], FS), measure.rise_time(out, FS)
        if abs(off) < PITCH_CENTS and abs(db) < LEVEL_DB:
            break
        here = np.log10(pressure)
        if past and abs(here - past[0]) > 1e-3:
            slope = np.clip((db - past[1]) / (here - past[0]), 8.0, 60.0)
        past = here, db
        pressure *= 10 ** np.clip(-db / slope, -0.3, 0.3)
        trim -= off
    return best and best[1:]


def _holds_after_slur(instrument, note, layer, row, lift, other=0.9):
    """Whether the note comes when the lips rise to it from `other` times their frequency, as in a slur from a lower harmonic."""
    controls, route = held_controls(instrument, note, layer, row[0], row[1], 0.7, lift=lift)
    t = np.arange(controls.shape[1]) * kernel.HOP / FS
    controls[kernel.LIP_FREQUENCY] *= other ** np.clip(1 - (t - 0.3) / 0.02, 0, 1)
    cup = Voice(instrument.air, instrument.lips.width, instrument.brassiness).render(controls, route)[1]
    f = instrument.frequency(note)
    found, steady = measure.pitch(cup[-int(0.2 * FS):], FS, f)
    return steady > 0.9 and abs(measure.cents(max(found, 1.0), f)) < SLUR_CENTS


def calibrate(instrument, tell=None, workers=None, notes=None, layers=range(len(LAYERS))):
    """`Calibration` of the instrument. tell: called with a text and a share from 0 to 1."""
    notes, layers = list(instrument.notes) if notes is None else list(notes), list(layers)
    instrument.air                      # computed once, before the threads

    def attempt(note, lift):
        rows, pressure, trim = [], 1200.0, -20.0
        for layer in layers:
            row = _search(instrument, note, layer, pressure, trim, lift=lift)
            if row is None or abs(row[2]) > WORST_CENTS or abs(row[3]) > WORST_DB or abs(row[1]) > LARGEST_TRIM \
                    or (rows and abs(row[1] - rows[-1][1]) > LARGEST_STEP):
                return None
            rows.append(row)
            pressure, trim = row[0] * 1.5, row[1]
        if not all(_holds_after_slur(instrument, note, layer, row, lift) for layer, row in zip(layers, rows)):
            return None
        return rows

    def one(note):
        for lift in LIFTS:
            if (rows := attempt(note, lift)) is not None:
                return rows, lift
        raise CalibrationError(f"{instrument.name}: note {note} does not speak at every dynamic")

    out, lifts = [], []
    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        for k, (rows, lift) in enumerate(pool.map(one, notes), 1):
            out.append(rows)
            lifts.append(lift)
            if tell:
                tell(f"note {notes[k - 1]}", k / len(notes))
    x = np.array(out)
    return Calibration(*(x[:, :, k] for k in range(6)), np.array(lifts))
