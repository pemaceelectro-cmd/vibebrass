"""Scoops, rips, plops, falls, doits and flutter tonguing, on the five instruments."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from vibebrass.calibration import measure
from vibebrass.dsp import brass_kernel as kernel
from vibebrass.dsp.air_column import FS
from vibebrass.performance.player import RATE, Note, Player, Style, segments
from vibebrass.plugin import container, instrument_file

NAMES = ("trumpet_bb", "trombone_tenor", "trombone_bass", "horn_double", "tuba_bb")
FILES = {name: instrument_file.read(container.FOLDER / f"{name}.vbinst") for name in NAMES}
CALM = Style(life=0, breath_noise=0, valve_noise_db=-200)
PLAYERS = {name: Player(*file[1:], CALM) for name, file in FILES.items()}
TRUMPET = PLAYERS["trumpet_bb"]
every = pytest.mark.parametrize("name", NAMES)


def run(function, items):
    with ThreadPoolExecutor() as pool:
        return list(pool.map(function, items))


def some_notes(name, step=3, margin=0):
    i = FILES[name][1]
    return list(range(i.lowest + margin, i.highest + 1, step))


def semitones(player, x, note, at, near=0.0, least=0.8):
    """Pitch against the written note, around a time. near: where it is expected."""
    f = player.instrument.frequency(note.pitch) * 2 ** (near / 12)
    half = int(max(0.02, 2 / f) * FS)
    found, steady = measure.pitch(x[int(at * FS) - half:int(at * FS) + half], FS, f)
    assert steady > least
    return measure.cents(found, f) / 100 + near


def highest_pulse(x, f):
    """dB of the period that stands out the most from those within 40 ms: what is heard as a click."""
    n = int(FS / f)
    peaks = np.abs(x[:len(x) // n * n]).reshape(-1, n).max(1)
    w, floor, out = max(3, int(0.04 * FS / n)), 0.05 * peaks.max(), 0.0
    for k in range(2, len(peaks) - 2):
        out = max(out, 20 * np.log10(peaks[k] / max(floor, *peaks[max(0, k - w):k - 1], *peaks[k + 2:k + w + 1])))
    return out


@every
def test_a_scoop_comes_from_below_and_lands_on_the_note(name):
    player = PLAYERS[name]

    def one(pitch):
        note = Note(0, 1.0, pitch, 3, approach=-2)
        x = player.render([note])[0]
        return semitones(player, x, note, 0.45), measure.level_db(x[int(0.4 * FS):int(0.8 * FS)]) - player.instrument.level_db(pitch, 3)
    landed, louder = np.array(run(one, some_notes(name, margin=2))).T
    assert np.max(np.abs(landed)) < 0.1 and np.max(np.abs(louder)) < 1.5
    c = player.controls([Note(0, 1.0, some_notes(name)[4], 3, approach=-2)])[0][kernel.LIP_FREQUENCY]
    assert 12 * np.log2(c[0] / c[int(0.5 * RATE)]) == pytest.approx(-2, abs=0.2)
    note = Note(0, 1.0, some_notes(name)[-3], 3, approach=-2)
    assert -2.4 < semitones(player, player.render([note])[0], note, 0.03, -2, 0.5) < -0.8


@every
@pytest.mark.parametrize("approach", [-12, 5])
def test_rips_and_plops_land_on_the_note(name, approach):
    """The horn is not asked for its highest notes, whose harmonics are too close for a plop."""
    player = PLAYERS[name]

    def one(pitch):
        note = Note(0, 1.0, pitch, 3, approach=approach)
        return semitones(player, player.render([note])[0], note, 0.6)
    pitches = some_notes(name)
    if name == "horn_double" and approach > 0:
        pitches = [p for p in pitches if p < 65]
    assert np.max(np.abs(run(one, pitches))) < 0.15


@every
@pytest.mark.parametrize("leave", [-5, -12, 5])
def test_falls_and_doits_go_where_they_are_told(name, leave):
    """Over the harmonics, without a click, and softer and softer. A horn stops at the nearest harmonic."""
    player = PLAYERS[name]
    i = player.instrument

    def one(pitch):
        note = Note(0, 1.0, pitch, 3, leave=leave)
        x = player.render([note])[0]
        assert abs(semitones(player, x, note, 0.35)) < 0.1
        last = measure.level_db(x[int(0.9 * FS):int(0.94 * FS)]) - measure.level_db(x[int(0.3 * FS):int(0.4 * FS)])
        # As far as the instrument allows, at 0.9 s.
        lasts = min(0.16 + 0.03 * abs(leave), 0.7 * 0.95)
        expected = leave * np.clip((0.9 - 0.95 + lasts) / lasts, 0, 1) ** 1.5
        return semitones(player, x, note, 0.9, expected, 0.0) - expected, last, highest_pulse(x[int(0.3 * FS):int(0.93 * FS)], i.frequency(pitch) * 2 ** (min(leave, 0) / 12))
    pitches = [p for p in some_notes(name, 2) if i.lowest + 5 <= p + leave <= i.highest - 1]
    missed, last, pulse = np.array(run(one, pitches)).T
    assert np.median(np.abs(missed)) < (3.0 if name == "horn_double" else 0.8)
    assert np.all(last < (-10 if leave == -12 else 0.5)) and np.median(last) < -2         # B flat 1 of the tuba hardly gets softer in a doit
    assert np.max(pulse) < 4 and np.median(pulse) < 1


def test_a_horn_rips_over_its_harmonics():
    """One tube, from the fourth harmonic to the eighth."""
    player = PLAYERS["horn_double"]
    c, route, _, _ = player.controls([Note(0, 1.0, 65, 3, approach=-12)])
    assert np.ptp(c[kernel.DELAY_A, :int(0.6 * RATE)]) < 10 and len(set(route[0])) == 1
    steps = 2 ** (np.round(12 * np.log2(c[kernel.LIP_FREQUENCY] / c[kernel.LIP_FREQUENCY, int(0.6 * RATE)]), 1) / 12)
    held = [v for v in np.unique(steps) if np.sum(steps == v) > 0.02 * RATE]
    assert len(held) >= 2 and held[0] == pytest.approx(0.5, abs=0.02)


def test_the_slide_of_a_trombone_does_what_is_heard():
    """A fall within the slide stays on one harmonic; a longer one goes to the next, and the slide comes back."""
    player = PLAYERS["trombone_tenor"]
    note = Note(0, 1.0, 58, 3, leave=-10)
    c = player.controls([note])[0]
    heard = np.where(c[kernel.FADE] < 0.5, c[kernel.DELAY_A], c[kernel.DELAY_B])
    metres = (heard - heard[0]) * 343 / (2 * FS)
    assert metres.max() < player.instrument.slide_length * 1.15 and metres.min() > -0.02
    assert np.min(np.diff(metres)) < -0.3
    assert player.controls([note])[3], "the slide is heard"


def test_an_effect_stays_within_the_notes_of_the_instrument():
    lowest = TRUMPET.instrument.lowest
    lips = [TRUMPET.controls([Note(0, 1.0, lowest + 2, 3, leave=leave)])[0][kernel.LIP_FREQUENCY] for leave in (-2, -30)]
    assert lips[0].min() == pytest.approx(lips[1].min(), rel=0.01)
    for name in NAMES:
        for pitch in (PLAYERS[name].instrument.lowest, PLAYERS[name].instrument.highest):
            x, refused = PLAYERS[name].render([Note(0, 0.6, pitch, 3, approach=a, leave=b) for a, b in [(-30, 30)]])
            assert np.isfinite(x).all() and np.abs(x).max() < 100 and not refused


def test_the_note_after_a_fall_is_tongued():
    line = segments([Note(0, 0.5, 70, articulation="legato", leave=-5), Note(0.5, 0.5, 72)])
    assert not line[1].slurred
    assert segments([Note(0, 0.5, 70, articulation="legato"), Note(0.5, 0.5, 72)])[1].slurred


def test_a_note_that_is_cut_does_not_fall_and_one_that_comes_back_is_not_scooped():
    line = segments([Note(0, 1.0, 70, approach=-2, leave=-5), Note(0.3, 0.3, 74)])
    assert [(s.note.pitch, s.begins, s.ends) for s in line] == [(70, True, False), (74, True, True), (70, False, True)]


@every
def test_flutter_tonguing_beats_in_tune(name):
    """20 to 30 times per second, close to the level of the plain note."""
    player = Player(*FILES[name][1:], replace(CALM, seed=3))
    i, part = player.instrument, slice(int(0.35 * FS), int(1.25 * FS))

    def one(pitch):
        plain, x = (player.render([Note(0, 1.4, pitch, 2, flutter=k)])[0][part] for k in (0.0, 1.0))
        f = i.frequency(pitch)
        w = int(max(0.008, 1 / f) * FS)
        envelope = np.sqrt(np.convolve(x * x, np.ones(w) / w, "valid"))
        beats = np.abs(np.fft.rfft((envelope - envelope.mean()) * np.hanning(len(envelope)), 1 << 19))
        hz = np.fft.rfftfreq(1 << 19, 1 / FS)
        band = (hz > 8) & (hz < 60)
        spectrum, at = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 19)), (hz > 0.94 * f) & (hz < 1.06 * f)
        return (hz[band][np.argmax(beats[band])], np.std(envelope) / envelope.mean(), measure.level_db(x) - measure.level_db(plain),
                measure.cents(hz[at][np.argmax(spectrum[at])], f))
    # Below 90 Hz the notes themselves are not much faster than the tongue.
    rate, depth, louder, off = np.array(run(one, [p for p in some_notes(name, 4) if i.frequency(p) > 90])).T
    # A few notes of the middle, which the tube holds best, beat twice per turn of the tongue, and less deeply.
    assert np.all((rate > 18) & (rate < 32) | (rate > 40) & (rate < 56)) and np.mean(rate < 32) > 0.7
    assert np.all(depth > 0.07) and np.median(depth) > 0.09
    assert np.all(np.abs(louder) < 5) and np.max(np.abs(off)) < 45


def test_flutter_starts_without_a_click():
    style = Style(seed=1)
    for name in NAMES:
        player = Player(*FILES[name][1:], style)
        for pitch in some_notes(name, 7, 5):
            plain, x = (np.abs(player.render([Note(0, 0.6, pitch, 3, flutter=k)])[0]) for k in (0.0, 1.0))
            assert 20 * np.log10(x[:int(0.15 * FS)].max() / plain[int(0.3 * FS):int(0.5 * FS)].max()) < 3


@pytest.mark.parametrize("name, mute", [(name, mute) for name in NAMES for mute in FILES[name][1].mutes])
def test_effects_with_the_mutes(name, mute):
    player = PLAYERS[name]
    middle = (player.instrument.lowest + player.instrument.highest) // 2

    def one(pitch):
        note = Note(0, 1.0, pitch, 3, mute=mute, opening=(0, 1), approach=-2, leave=-7)
        x = player.render([note])[0]
        return semitones(player, x, note, 0.42), highest_pulse(x[int(0.3 * FS):int(0.93 * FS)], player.instrument.frequency(pitch - 7))
    landed, pulse = np.array(run(one, range(middle, middle + 12, 3))).T
    assert np.max(np.abs(landed)) < 0.25 and np.max(pulse) < 5


def test_without_effects_nothing_changes():
    """The lines that serve the effects leave the controls of a plain note alone."""
    notes = [Note(0, 0.5, 65, articulation="legato"), Note(0.5, 0.5, 70), Note(1.1, 0.4, 74, articulation="staccato")]
    plain = TRUMPET.controls(notes)[0]
    late = TRUMPET.controls([*notes, Note(3.0, 0.5, 70, approach=-2, leave=-5, flutter=1.0)])[0]
    n = int(1.4 * RATE)
    assert np.array_equal(plain[:, :n], late[:, :n])
