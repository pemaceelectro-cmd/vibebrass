"""Slurs of every instrument, whatever the instant of the change, and the timbre of soft notes."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest

from vibebrass.calibration import measure
from vibebrass.calibration.notes import play as held
from vibebrass.dsp.air_column import FS
from vibebrass.performance.player import Note, Player, Style
from vibebrass.plugin import container, instrument_file

FILES = {name: instrument_file.read(container.FOLDER / f"{name}.vbinst")[1:] for name in ("trumpet_bb", "trombone_tenor", "trombone_bass", "horn_double", "tuba_bb")}
CALM = Style(life=0, breath_noise=0, valve_noise_db=-200)


def run(function, items):
    with ThreadPoolExecutor() as pool:
        return list(pool.map(function, items))


def hole(name, first, second, change, layer=2):
    """s during which the level, over a period or 10 ms, is more than 6 dB under the softer of the two notes."""
    instrument, calibration = FILES[name]
    x = Player(instrument, calibration, CALM).render([Note(0, change, first, layer, "legato"), Note(change, 0.45, second, layer)], tail=0)[0]
    n = int(max(0.01, 1 / instrument.frequency(min(first, second))) * FS)
    level = np.sqrt(np.convolve(x * x, np.ones(n) / n, "same"))
    at = int(change * FS)
    floor = min(np.median(level[at - int(0.13 * FS):at - int(0.03 * FS)]), np.median(level[at + int(0.26 * FS):at + int(0.38 * FS)]))
    return np.sum(level[at - int(0.02 * FS):at + int(0.24 * FS)] < 0.5 * floor) / FS


@pytest.mark.parametrize("name", FILES)
def test_a_slur_does_not_depend_on_the_instant_of_the_change(name):
    """The buzz takes over from the swing of the lips. Against it, the same slur could stop for 0.1 s or not at all, by chance."""
    instrument = FILES[name][0]
    middle = (instrument.lowest + instrument.highest) // 2
    slurs = [(a, a + d) for a in (instrument.lowest + 6, middle, middle + 5) for d in (5, -5)]
    items = [(a, b, 0.35 + k / 5 / instrument.frequency(a)) for a, b in slurs for k in range(5)]
    holes = np.array(run(lambda i: hole(name, *i), items)).reshape(len(slurs), 5)
    assert holes.max() < 0.06 and np.median(np.ptp(holes, axis=1)) < 0.02


@pytest.mark.parametrize("name, slurs", [("horn_double", ((58, 60), (62, 60), (65, 67), (60, 57))), ("tuba_bb", ((50, 48), (53, 51), (46, 44), (46, 48)))])
def test_slurs_with_valves_are_those_of_a_player(name, slurs):
    """The lips bend the end of the note before towards the next one, the sound gives way when a valve moves, and no two slurs are alike."""
    instrument, calibration = FILES[name]
    rows = [[instrument.ways[n - instrument.lowest][1] for n in pair] for pair in slurs]
    assert sum(a == b for a, b in rows) >= 2

    def one(item):
        seed, (a, b) = item
        x = Player(instrument, calibration, Style(seed=seed, breath_noise=0, valve_noise_db=-200)).render([Note(0, 0.6, a, 2, "legato"), Note(0.6, 0.6, b, 2)], tail=0)[0]
        f = instrument.frequency(a)
        early, late = (measure.cents(measure.pitch(x[int(t * FS):int((t + 0.03) * FS)], FS, f)[0], f) for t in (0.46, 0.565))
        n = int(max(0.012, 1.5 / instrument.frequency(min(a, b))) * FS)
        level = np.sqrt(np.convolve(x * x, np.ones(n) / n, "same"))
        return (late - early) * np.sign(b - a), 20 * np.log10(level[int(0.57 * FS):int(0.7 * FS)].min() / min(level[int(0.48 * FS)], level[int(1.0 * FS)]))
    bends, dips = np.moveaxis(np.array(run(one, [(seed, pair) for pair in slurs for seed in range(8)])).reshape(len(slurs), 8, 2), 2, 0)
    assert np.median(bends) > 4 and -11 < np.median(dips) < -3.5 and np.median(np.std(dips, axis=1)) > 0.5


@pytest.mark.parametrize("name", FILES)
def test_round_lips_make_soft_notes_darker(name):
    """The same note at the same level, with lips that open at once over their whole width: as before, and too bright against real instruments."""
    instrument, calibration = FILES[name]
    flat = replace(instrument, lips=replace(instrument.lips, roundness=0.0))
    flat.__dict__["air"] = instrument.air

    def treble(item):
        which, row = item
        wanted = instrument.level_db(instrument.ways[row][0], 0)
        pressure = calibration.pressure[row, 0]
        for _ in range(5):
            x = held(which, row, 0, pressure, calibration.trim[row, 0], lift=calibration.lift[row])[0][-int(0.3 * FS):]
            pressure *= 10 ** (np.clip(wanted - measure.level_db(x), -6, 6) / 30)
        power, f = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2, np.fft.rfftfreq(len(x), 1 / FS)
        return 10 * np.log10(power[f > 8 * instrument.frequency(instrument.ways[row][0])].sum() / power.sum())
    rows = range(4, len(instrument.notes) - 8, 6)
    found = np.array(run(treble, [(which, row) for which in (flat, instrument) for row in rows])).reshape(2, -1)
    assert np.median(found[0] - found[1]) > 2
