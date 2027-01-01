"""The trombones as delivered: positions, every note in tune, the glissando of the slide, and slurs that hide it."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from vibebrass.calibration import measure
from vibebrass.dsp.air_column import FS
from vibebrass.model.bore import input_impedance, resonances
from vibebrass.performance.player import Note, Player, Style
from vibebrass.plugin import container, instrument_file
from vibebrass.presets.fields import PresetError
from vibebrass.presets.library import Library

FILES = {name: instrument_file.read(container.FOLDER / f"trombone_{name}.vbinst") for name in ("tenor", "bass")}
TENOR, BASS = FILES["tenor"][1], FILES["bass"][1]
CALM = Style(life=0, breath_noise=0, valve_noise_db=-200)
both = pytest.mark.parametrize("name", ["tenor", "bass"])


def player(name, style=CALM):
    return Player(*FILES[name][1:], style)


def play(name, *notes, style=CALM):
    return player(name, style).render(notes)[0]


def cents(x, begin, end, f, least=0.9):
    found, steady = measure.pitch(x[int(begin * FS):int(end * FS)], FS, f)
    assert steady > least
    return measure.cents(found, f)


def level(x):
    return np.sqrt(np.convolve(x * x, np.ones(1920) / 1920, "same"))


def run(function, items):
    with ThreadPoolExecutor() as pool:
        return list(pool.map(function, items))


def position(instrument, note):
    """(harmonic, valves, travel of the slide in cm)."""
    harmonic, route = instrument.fingering(note)
    return harmonic, instrument.pressed(route), 50 * instrument.slide(note - instrument.lowest)


@both
def test_the_file_is_that_of_the_preset(name):
    assert FILES[name][0] == Library().load("instrument", f"trombone_{name}")


def test_positions_are_those_of_a_trombone():
    assert position(TENOR, 58) == (4, set(), pytest.approx(0, abs=0.1))             # B flat 3, first position
    assert position(TENOR, 57) == (4, set(), pytest.approx(9, abs=1))               # A3, second
    assert position(TENOR, 55) == (4, set(), pytest.approx(28, abs=1))              # G3, fourth
    assert position(TENOR, 48) == (3, {1}, pytest.approx(0, abs=0.5))               # C3, with the valve
    assert position(BASS, 38) == (2, {1, 2}, pytest.approx(0, abs=0.1))             # D2, with both
    seventh = [k for k, (note, harmonic, route) in enumerate(TENOR.ways) if note == 52 and harmonic == 4 and not TENOR.pressed(route)]
    assert 50 * TENOR.slide(seventh[0]) == pytest.approx(62, abs=1)                 # E3 in the seventh


def test_natural_intonation():
    """The slide corrects most of the harmonics, but cannot be shorter than shut."""
    assert TENOR.natural_cents(62) == pytest.approx(-13.7, abs=0.1)                 # 5th harmonic, first position
    assert TENOR.natural_cents(61) == pytest.approx(-2.7, abs=0.1)
    assert TENOR.natural_cents(67) == pytest.approx(-6.2, abs=0.1)                  # 7th, second position made shorter
    for instrument in (TENOR, BASS):
        assert max(abs(instrument.way_cents(k)) for k in range(len(instrument.ways))) < 16


@both
def test_resonances_make_a_harmonic_series(name):
    f = np.arange(30.0, 700.0, 0.5)
    found = resonances(f, input_impedance(FILES[name][1].bore, f))[0]
    cents = 1200 * np.log2(found[1:10] / np.arange(2, 11))
    assert np.ptp(cents[1:]) < 35 and np.ptp(cents) < 65            # the second is a little low
    assert 1200 * np.log2(found[0] * 2 / found[1]) < -400


@both
def test_every_note_speaks_in_tune_and_soon(name):
    instrument = FILES[name][1]

    def one(item):
        pitch, layer = item
        x = play(name, Note(0, 1.1, pitch, layer))
        held = x[int(0.7 * FS):int(FS)]
        return (cents(x, 0.7, 1.0, instrument.frequency(pitch)), measure.level_db(held) - instrument.level_db(pitch, layer),
                measure.rise_time(x[:int(FS)], FS), measure.centroid(held, FS))
    found = np.array(run(one, [(p, k) for p in instrument.notes for k in (0, 2, 4)]))
    assert np.max(np.abs(found[:, 0])) < 3 and np.max(np.abs(found[:, 1])) < 1.5 and np.max(found[:, 2]) < 0.13
    bright = found[:, 3].reshape(-1, 3)
    assert np.all(np.diff(bright, axis=1) > 0) and np.all(bright[:, 2] > 1.5 * bright[:, 0])


@both
def test_a_glissando_slides_without_a_hole_or_a_step(name):
    p = player(name)

    def one(item):
        a, b, layer = item
        notes = [Note(0, 1.0, a, layer, "glissando"), Note(1.0, 0.7, b, layer)]
        if p.broken_glissandos(notes):
            return None
        x, row = p.render(notes)[0], p._ways(p._line(notes)[0])[0][1]
        loud = level(x)
        dip = loud[int(0.25 * FS):int(1.2 * FS)].min() / min(loud[int(0.25 * FS)], loud[int(1.4 * FS)])
        f = p.instrument.frequency(a)
        way = np.array([cents(x, t - 0.04, t + 0.04, f, 0.5) for t in np.arange(0.3, 1.05, 0.05)]) * np.sign(b - a)
        return cents(x, 1.35, 1.6, p.instrument.frequency(b, 0, row)), 20 * np.log10(dip), np.diff(way).min(), np.diff(way).max()
    notes = p.instrument.notes
    items = [(a, b, layer) for a in notes for b in notes if 0 < abs(a - b) <= 6 for layer in (1, 3)][::9]
    found = [r for r in run(one, items) if r]
    assert len(found) > 0.6 * len(items)
    off, dips, back, most = np.array(found).T
    assert np.max(np.abs(off)) < 5 and dips.min() > -5.5
    assert back.min() > -6 and most.max() < 150         # always the same way, by less than its fastest in 50 ms


def test_a_slur_of_the_slide_is_that_of_a_real_one():
    """Measured on real trombones: the slide is heard leaving the note before, crosses the middle fast, and the breath gives way there."""
    p = player("tenor")
    for a, b in ((58, 56), (55, 58), (65, 63)):
        x, f = p.render([Note(0, 0.6, a, 2, "legato"), Note(0.6, 0.6, b, 2)])[0], p.instrument.frequency(a)
        way = np.array([cents(x, t - 0.015, t + 0.015, f, 0.5) for t in (0.45, 0.56, 0.68)]) / (100 * (b - a))
        assert abs(way[0]) < 0.05 and 0.08 < way[1] < 0.45 and way[2] > 0.9
        loud = 20 * np.log10(level(x)[int(0.4 * FS):int(0.8 * FS)])
        assert 3 < min(loud[0], loud[-1]) - loud.min() < 9


def test_the_slide_leaves_before_another_harmonic_speaks():
    p = player("tenor")                 # F3 in first position, G3 in fourth: the F falls a little before the G
    x = p.render([Note(0, 0.6, 53, 2, "legato"), Note(0.6, 0.6, 55, 2)])[0]
    assert -90 < cents(x, 0.575, 0.605, p.instrument.frequency(53), 0.5) < -15
    assert abs(cents(x, 0.9, 1.1, p.instrument.frequency(55))) < 5


def test_no_two_glissandos_are_alike():
    notes = [Note(0, 1.0, 53, 2, "glissando"), Note(1.0, 0.7, 58, 2)]
    ways = []
    for seed in (1, 2, 3, 4):
        x = Player(TENOR, FILES["tenor"][2], Style(seed=seed)).render(notes)[0]
        ways.append([cents(x, t - 0.03, t + 0.03, TENOR.frequency(53), 0.5) for t in np.arange(0.4, 0.95, 0.05)])
    assert 25 < np.max(np.ptp(ways, axis=0)) < 200 and np.min(np.diff(ways, axis=1)) > -10


def test_a_glissando_stays_on_one_harmonic_and_the_impossible_is_reported():
    p = player("tenor")
    whole = [Note(0, 1, 40, 2, "glissando"), Note(1, 1, 46)]                     # seventh to first position
    rows, slid = p._ways(p._line(whole)[0])
    ways = [TENOR.ways[r] for r in rows]
    assert slid == [False, True] and [w[1] for w in ways] == [2, 2] and not any(TENOR.pressed(w[2]) for w in ways)
    assert p.broken_glissandos(whole) == []
    far = [Note(0, 1, 46, 2, "glissando"), Note(1, 1, 58)]                       # an octave
    apart = [Note(0, 1, 57, 2, "glissando"), Note(1.5, 1, 58)]
    assert p.broken_glissandos(far) == far[:1] and p.broken_glissandos(apart) == apart[:1]
    chain = [Note(0, 1, 65, 2, "glissando"), Note(1, 1, 62, 2, "glissando"), Note(2, 1, 64)]
    assert p.broken_glissandos(chain) == []
    from vibebrass.performance.player import segments
    assert [s.slurred for s in segments(far)] == [False, True]


def test_a_trumpet_has_no_glissando():
    trumpet = Player(*instrument_file.read(container.FOLDER / "trumpet_bb.vbinst")[1:], CALM)
    notes = [Note(0, 0.5, 70, 2, "glissando"), Note(0.5, 0.5, 72)]
    assert trumpet.broken_glissandos(notes) == notes[:1] and trumpet.render(notes)[0].any()


@both
def test_slurs_reach_the_note_and_start_softly(name):
    p = player(name)

    def one(item):
        a, b, layer = item
        x = p.render([Note(0, 0.6, a, layer, "legato"), Note(0.6, 0.7, b, layer)])[0]
        loud = level(x)
        before, after = loud[int(0.52 * FS)], loud[int(1.15 * FS)]
        return (cents(x, 1.0, 1.2, p.instrument.frequency(b)), np.sum(loud[int(0.59 * FS):int(FS)] < 0.5 * min(before, after)) / FS,
                20 * np.log10(loud[int(0.61 * FS):int(FS)].max() / max(before, after)))
    notes = p.instrument.notes
    off, holes, bumps = np.array(run(one, [(a, b, layer) for a in notes for b in notes if 0 < abs(a - b) <= 12 for layer in (1, 3)][::13])).T
    assert np.max(np.abs(off)) < 5
    assert np.percentile(holes, 90) < 0.05 and np.percentile(bumps, 90) < 2


def test_a_slurred_scale_has_no_click_and_no_hole():
    up = [46, 48, 50, 51, 53, 55, 57, 58, 60, 62, 63, 65, 67, 69, 70]
    line = up + up[-2::-1]

    def one(seed):
        x = play("tenor", *[Note(0.25 * k, 0.25, p, articulation="legato") for k, p in enumerate(line)], style=Style(seed=seed, breath_noise=0, valve_noise_db=-200))
        wave = np.abs(x)

        def peak(a, b):
            return wave[int(a * FS):int(b * FS)].max()
        over = [20 * np.log10(peak(t, t + 0.07) / max(peak(t - 0.06, t - 0.005), peak(t + 0.09, t + 0.245))) for t in 0.25 * np.arange(1, len(line))]
        loud = np.sqrt(np.convolve(x * x, np.ones(960) / 960, "same"))[int(0.1 * FS):int((0.25 * len(line) - 0.05) * FS)]
        quiet = np.diff(np.r_[0, loud < 0.4 * np.median(loud), 0].astype(int))
        return max(over), max(np.flatnonzero(quiet < 0) - np.flatnonzero(quiet > 0), default=0) / FS
    clicks, holes = np.array(run(one, range(1, 7))).T
    assert max(clicks) < 3 and max(holes) < 0.045         # 8 dB under the usual level: a light dip, in the lowest notes


def test_the_slide_is_heard_a_little():
    notes = [Note(0, 0.4, 52, 1, "legato"), Note(0.4, 0.4, 47 + 3, 1)]
    moving = play("tenor", *notes, style=Style(life=0, breath_noise=0)) - play("tenor", *notes)
    assert 0 < np.abs(moving).max() < 0.02 * np.abs(play("tenor", *notes)).max()


def test_a_second_valve_needs_a_first():
    library = Library()
    doc = library.load("instrument", "trombone_bass")
    doc["parameters"]["slide"]["first_valve"] = 0.0
    with pytest.raises(PresetError, match="needs a first"):
        library.build(doc)
    doc["parameters"]["slide"]["second_valve"] = 0.0
    with pytest.raises(PresetError, match="no position"):
        library.build(doc)


@pytest.mark.parametrize("file", ["trumpet_bb", "trombone_tenor", "trombone_bass"])
def test_short_and_accented_notes_are_as_loud_as_the_others(file):
    p = Player(*instrument_file.read(container.FOLDER / f"{file}.vbinst")[1:], CALM)

    def one(item):
        pitch, layer, articulation = item
        x = p.render([Note(0, 0.3, pitch, layer, articulation)])[0]
        energy = np.cumsum(x * x)
        return 10 * np.log10(np.max(energy[4800:] - energy[:-4800]) / 4800) + 94 - p.instrument.level_db(pitch, layer)
    items = [(pitch, layer) for pitch in p.instrument.notes[::4] for layer in (1, 3)]
    loud = {a: np.array(run(one, [(*i, a) for i in items])) for a in ("normal", "accent", "staccato", "staccatissimo")}
    assert np.all(np.abs(loud["staccato"] - loud["normal"]) < 2.7) and np.all(np.abs(loud["staccatissimo"] - loud["normal"]) < 3.2)
    assert np.all(loud["accent"] > loud["normal"] + 0.5)


@pytest.mark.parametrize("file", ["trumpet_bb", "trombone_tenor", "trombone_bass", "horn_double", "tuba_bb"])
def test_notes_do_not_start_with_a_click(file):
    """The highest pulse of the start, against those of the note once it is held."""
    p = Player(*instrument_file.read(container.FOLDER / f"{file}.vbinst")[1:], CALM)

    def one(item):
        wave = np.abs(p.render([Note(0, 0.9, *item)])[0])
        return 20 * np.log10(wave[:int(0.1 * FS)].max() / wave[int(0.45 * FS):int(0.8 * FS)].max())
    clicks = run(one, [(pitch, layer) for pitch in p.instrument.notes[::4] for layer in (1, 3, 4)])
    assert max(clicks) < 4.7 and np.percentile(clicks, 90) < 3.3


@both
def test_a_valve_does_not_click_in_a_slur(name):
    p = player(name)
    ways = {pitch: p.instrument.fingering(pitch) for pitch in p.instrument.notes}
    items = [(a, b) for a in ways for b in ways if 0 < b - a <= 7 and ways[a][0] == ways[b][0] and
             p.instrument.pressed(ways[a][1]) != p.instrument.pressed(ways[b][1])][::3]

    def one(item):
        wave = np.abs(p.render([Note(0, 0.6, item[0], 1, "legato"), Note(0.6, 0.7, item[1], 1)])[0])

        def peak(a, b):
            return wave[int((0.6 + a) * FS):int((0.6 + b) * FS)].max()
        return 20 * np.log10(peak(0, 0.08) / max(peak(-0.1, -0.01), peak(0.3, 0.6)))
    assert max(run(one, items)) < 3
