"""The trumpets, tenor trombones and horns that are not the first of their kind: as sure as the first ones, and not the same."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from vibebrass.calibration import measure
from vibebrass.dsp.air_column import FS
from vibebrass.performance.player import Note, Player, Style
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.instruments import FAMILIES, another
from vibebrass.presets.library import Library

CALM = Style(life=0, breath_noise=0, valve_noise_db=-200)
FILES = {id_: instrument_file.read(container.FOLDER / f"{id_}.vbinst") for family in FAMILIES for id_ in family}
PLAYERS = {id_: Player(*file[1:], CALM) for id_, file in FILES.items()}
OTHERS = [id_ for family in FAMILIES for id_ in family[1:]]


def run(function, items):
    with ThreadPoolExecutor() as pool:
        return np.array(list(pool.map(function, items)))


def test_one_more_player_gets_another_instrument():
    assert another("horn_double", ["horn_double"]) == "horn_double_2"
    assert another("horn_double_2", ["horn_double_2", "trumpet_bb"]) == "horn_double"
    assert another("trumpet_bb", ["trumpet_bb", "trumpet_bb_2", "trumpet_bb_3"]) == "trumpet_bb"
    assert another("tuba_bb", ["tuba_bb"]) == "tuba_bb" and another("my_horn", ["my_horn"]) == "my_horn"


def test_they_are_numbered_and_their_files_are_those_of_the_presets():
    library = Library(user="/nonexistent")
    for family in FAMILIES:
        names = [library.entries["instrument"][id_].name for id_ in family]
        assert [n[-2:] for n in names] == [f" {k}" for k in range(1, len(family) + 1)] and len({n[:-1] for n in names}) == 1
        for id_ in family:
            assert FILES[id_][0] == library.load("instrument", id_)


@pytest.mark.parametrize("id_", OTHERS)
def test_every_note_speaks_in_tune(id_):
    _, instrument, calibration = FILES[id_]
    usual = len(instrument.notes) if instrument.kind == "slide" else len(instrument.bare_ways)
    assert calibration.pressure[:usual].min() > 0

    def one(item):
        row, layer = item
        pitch, _, route = instrument.ways[row]
        x = PLAYERS[id_].render([Note(0, 1.3, pitch, layer, stopped=instrument.stopped(route))])[0]
        held, f = x[int(0.9 * FS):int(1.2 * FS)], instrument.frequency(pitch, 0.0, row)
        found, steady = measure.pitch(held, FS, f)
        return measure.cents(max(found, 1.0), f), steady, measure.level_db(held) - instrument.level_db(pitch, layer, row)

    off, steady, level = run(one, [(row, layer) for row in range(usual) for layer in ((0, 4), (2,))[row % 2]]).T
    assert np.max(np.abs(off)) < 10 and np.min(steady) > 0.9 and np.max(np.abs(level)) < 2


@pytest.mark.parametrize("id_", OTHERS)
def test_slurs_reach_the_note(id_):
    instrument = FILES[id_][1]

    def one(item):
        a, b = item
        x = PLAYERS[id_].render([Note(0, 0.6, a, 2, "legato"), Note(0.6, 0.7, b, 2)])[0]
        f = instrument.frequency(b)
        found, steady = measure.pitch(x[int(1.0 * FS):int(1.25 * FS)], FS, f)
        return measure.cents(max(found, 1.0), f) if steady > 0.9 else 1e3

    low, high = instrument.lowest, instrument.highest
    assert np.max(np.abs(run(one, [(a, a + d) for a in range(low + 2, high - 1, 2) for d in (-2, 1, 2, 5, -7) if low <= a + d <= high]))) < 30


@pytest.mark.parametrize("family", FAMILIES)
def test_no_two_sound_the_same(family):
    """Above 1.5 kHz, where the colour of an instrument is, two of a family differ by more than 1 dB in the mean. Two performances of one do not."""
    first = FILES[family[0]][1]
    pitches = range(first.lowest + 12, first.highest - 8, 4)

    def colour(id_, pitch):
        x = PLAYERS[id_].render([Note(0, 1.2, pitch, 2.5)])[0][int(0.6 * FS):int(1.1 * FS)]
        power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        f = np.fft.rfftfreq(len(x), 1 / FS)
        return [10 * np.log10(power[(f >= low) & (f < 1.5 * low)].sum()) for low in (1500, 2250, 3375)]

    heard = {id_: run(lambda p, i=id_: colour(i, p), pitches) for id_ in family}
    for k, a in enumerate(family):
        for b in family[k + 1:]:
            assert np.mean(np.abs(heard[a] - heard[b])) > 1.0


@pytest.mark.parametrize("family", FAMILIES)
def test_each_has_its_own_intonation(family):
    notes = FILES[family[0]][1].notes
    cents = np.array([[FILES[id_][1].natural_cents(n) for n in notes] for id_ in family])
    assert np.all(np.ptp(cents, axis=0) < 30) and all(np.max(np.abs(a - b)) > 4 for k, a in enumerate(cents) for b in cents[k + 1:])
