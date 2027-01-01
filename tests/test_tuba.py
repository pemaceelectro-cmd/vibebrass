"""The tuba as delivered: fingerings, resonances, every note in tune, short notes as loud as the others, and slurs without clicks."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from vibebrass.calibration import measure
from vibebrass.dsp import brass_kernel as kernel
from vibebrass.dsp.air_column import FS
from vibebrass.dsp.voice import Voice
from vibebrass.model.bore import input_impedance, resonances
from vibebrass.performance.player import Note, Player, Style
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.library import Library

DOC, TUBA, CALIBRATION = instrument_file.read(container.FOLDER / "tuba_bb.vbinst")
CALM = Style(life=0, breath_noise=0, valve_noise_db=-200)
PLAYER = Player(TUBA, CALIBRATION, CALM)
B_FLAT = 29.135


def cents(x, begin, end, f):
    found, steady = measure.pitch(x[int(begin * FS):int(end * FS)], FS, f)
    assert steady > 0.85
    return measure.cents(found, f)


def level(x):
    """Over 50 ms: two periods of the lowest note at least."""
    return np.sqrt(np.convolve(x * x, np.ones(4800) / 4800, "same"))


def run(function, items):
    with ThreadPoolExecutor() as pool:
        return np.array(list(pool.map(function, items)))


def test_the_file_is_that_of_the_preset():
    assert DOC == Library().load("instrument", "tuba_bb")


def test_fingerings_are_those_of_four_valves():
    def fingers(note):
        harmonic, route = TUBA.fingering(note)
        return harmonic, TUBA.pressed(route)
    assert fingers(34) == (2, set()) and fingers(41) == (3, set()) and fingers(46) == (4, set()) and fingers(58) == (8, set())
    assert fingers(29) == (2, {4}) and fingers(28) == (2, {2, 4}) and fingers(27) == (2, {1, 4}) and fingers(26) == (2, {1, 2, 4})
    assert fingers(38) == (3, {1, 2}) and fingers(36) == (3, {4})
    assert max(abs(TUBA.natural_cents(n)) for n in TUBA.notes) < 16


def test_resonances_make_a_harmonic_series():
    f = np.arange(15.0, 330.0, 0.25)
    found, _ = resonances(f, input_impedance(TUBA.bore, f))
    offsets = [1200 * np.log2(found[np.argmin(abs(found - n * B_FLAT))] / (n * B_FLAT)) for n in range(2, 11)]
    assert np.ptp(offsets) < 35


@pytest.mark.parametrize("drop", [0, 8])
def test_the_loop_has_the_impedance_of_the_bore(drop):
    """As for the trumpet: the filters are long enough for this bell."""
    air, n = TUBA.air, 2 * FS
    voice = Voice(air, 0.025, 0.0)
    voice.state[1][4], voice.state[1][kernel.Y] = 1.0, -1e-3
    controls = np.zeros((kernel.CONTROLS, n // kernel.HOP + 1))
    controls[kernel.LIP_FREQUENCY], controls[kernel.LIP_MASS], controls[kernel.LIP_Q], controls[kernel.LIP_OPENING] = 100, 1, 5, -1e-3
    controls[kernel.DELAY_A] = air.delays[drop]
    cup = voice.render(controls, np.full((2, controls.shape[1]), drop, np.int64))[1]
    band = slice(60, 700)
    f = np.fft.rfftfreq(n, 1 / FS)[band]
    a, high_a = resonances(f, np.abs(np.fft.rfft(cup)[band]) / FS / TUBA.bore.compliance)
    b, high_b = resonances(f, np.abs(input_impedance(TUBA.bore, f, TUBA.valve_lengths[drop])))
    assert len(a) == len(b)
    assert np.max(np.abs(1200 * np.log2(a / b))) < 15 and np.max(np.abs(20 * np.log10(high_a / high_b))) < 1.5


def test_every_note_speaks_in_tune_and_soon():
    def one(item):
        x = PLAYER.render([Note(0, 1.3, *item)])[0]
        held = x[int(0.8 * FS):int(1.2 * FS)]
        loud = level(x)
        return (cents(x, 0.8, 1.2, TUBA.frequency(item[0])), measure.level_db(held) - TUBA.level_db(*item),
                np.argmax(loud > 0.7 * np.sqrt(np.mean(held ** 2))) / FS, measure.centroid(held, FS))
    found = run(one, [(p, k) for p in TUBA.notes for k in (0, 2, 4)])
    assert np.max(np.abs(found[:, 0])) < 4 and np.max(np.abs(found[:, 1])) < 1 and np.max(found[:, 2]) < 0.23
    bright = found[:, 3].reshape(-1, 3)
    assert np.all(bright[:, 2] > 1.4 * bright[:, 0])


def test_notes_outside_the_range_are_refused():
    wrong = [Note(0, 0.2, TUBA.lowest - 1), Note(0.3, 0.2, TUBA.highest + 1)]
    out, refused = PLAYER.render([*wrong, Note(1, 0.2, 40)])
    assert refused == wrong and out.any()


def test_short_and_accented_notes_are_as_loud_as_the_others():
    def one(item):
        x = PLAYER.render([Note(0, 0.5, *item)])[0]
        energy = np.cumsum(x * x)
        return 10 * np.log10(np.max(energy[4800:] - energy[:-4800]) / 4800)
    items = [(pitch, layer) for pitch in TUBA.notes for layer in (1, 3)][::3]
    loud = {a: run(one, [(*i, a) for i in items]) for a in ("normal", "accent", "staccato", "staccatissimo")}
    assert np.all(np.abs(loud["staccato"] - loud["normal"]) < 2.7) and np.all(np.abs(loud["staccatissimo"] - loud["normal"]) < 3.2)
    assert np.all(loud["accent"] > loud["normal"] + 1)


def test_low_staccatos_stay_short():
    def one(pitch):
        x = PLAYER.render([Note(0, 0.6, pitch, 2, "staccato")])[0]
        loud = level(x)
        return np.flatnonzero(loud > 0.3 * loud.max())[-1] / FS
    assert np.max(run(one, TUBA.notes)) < 0.5          # the tube rings a little after 0.3 s


def test_slurs_reach_the_note_without_a_click():
    def one(item):
        first, second, layer = item
        x = PLAYER.render([Note(0, 0.7, first, layer, "legato"), Note(0.7, 0.8, second, layer)])[0]
        loud, wave = level(x), np.abs(x)

        def peak(a, b):
            return wave[int(a * FS):int(b * FS)].max()
        before, after = loud[int(0.58 * FS)], loud[int(1.3 * FS)]
        near = loud[int(0.68 * FS):int(1.15 * FS)]
        return (cents(x, 1.1, 1.4, TUBA.frequency(second)), np.sum(near < 0.5 * min(before, after)) / FS, 20 * np.log10(near.max() / max(before, after)),
                20 * np.log10(peak(0.7, 0.82) / max(peak(0.55, 0.69), peak(1.05, 1.35))))
    off, holes, bumps, clicks = run(one, [(a, b, k) for a in TUBA.notes for b in TUBA.notes if 0 < abs(a - b) <= 12 for k in (1, 3)][::9]).T
    assert np.max(np.abs(off)) < 10
    assert np.percentile(holes, 90) < 0.08 and np.max(holes) < 0.2 and np.max(bumps) < 4 and np.percentile(clicks, 90) < 3


@pytest.mark.parametrize("up", [(26, 28, 30, 31, 33, 34, 36, 38), (34, 36, 38, 39, 41, 43, 45, 46, 48, 50, 51, 53, 55, 57, 58)])
def test_a_slurred_scale_has_no_click(up):
    line = up + up[-2::-1]

    def one(seed):
        wave = np.abs(Player(TUBA, CALIBRATION, Style(seed=seed, breath_noise=0, valve_noise_db=-200)).render(
            [Note(0.3 * k, 0.3, p, articulation="legato") for k, p in enumerate(line)])[0])

        def peak(a, b):
            return wave[int(a * FS):int(b * FS)].max()
        return max(20 * np.log10(peak(t, t + 0.1) / max(peak(t - 0.1, t - 0.005), peak(t + 0.12, t + 0.29))) for t in 0.3 * np.arange(1, len(line)))
    assert np.max(run(one, range(1, 7))) < 3.5
